#include <cstdint>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <vector>
#if defined(__AVX512BW__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#include <atomic>
#ifdef _OPENMP
#include <omp.h>
#else
#include <thread>
#endif

// Portable multi-core dynamic chunk runner: uses OpenMP when compiled with -fopenmp,
// otherwise C++17 std::thread (gives macOS wheels multi-core speed with zero libomp dependency).
template <typename WorkerFn>
static inline void _parallax_parallel_chunks(int32_t n_items, int32_t chunk, WorkerFn&& worker) {
    if (n_items <= 0) return;
    if (chunk < 1) chunk = 1;
    std::atomic<int32_t> cursor{0};
    auto next_range = [&](int32_t& b0, int32_t& b1) -> bool {
        b0 = cursor.fetch_add(chunk, std::memory_order_relaxed);
        if (b0 >= n_items) return false;
        b1 = std::min(n_items, b0 + chunk);
        return true;
    };
#ifdef _OPENMP
    #pragma omp parallel
    {
        worker(next_range);
    }
#else
    int n_thr = (int)std::thread::hardware_concurrency();
    if (const char* env = std::getenv("OMP_NUM_THREADS")) {
        int ev = std::atoi(env);
        if (ev > 0) n_thr = ev;
    }
    if (n_thr < 1) n_thr = 1;
    int32_t n_chunks = (n_items + chunk - 1) / chunk;
    if (n_thr > n_chunks) n_thr = n_chunks;
    if (n_thr <= 1) {
        worker(next_range);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve((size_t)(n_thr - 1));
    for (int t = 1; t < n_thr; ++t) pool.emplace_back([&]() { worker(next_range); });
    worker(next_range);
    for (auto& th : pool) th.join();
#endif
}

#if defined(__AVX512BW__) || defined(__AVX2__)
static constexpr int32_t TCONF_SQRT_Q8[8] = {256, 0, 105, 148, 181, 209, 234, 256};
#endif
static constexpr float TCONF_SQRT_LUT[8] = {
    1.0f, 0.0f, 0.40824829f, 0.57735027f, 0.70710678f, 0.81649658f, 0.91287093f, 1.0f
};

extern "C" {

int32_t parallax_native_abi_version() { return 27; }
void parallax_cpu_set_num_threads(int32_t n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads((int)n);
#else
    (void)n;
#endif
}
int32_t parallax_cpu_get_max_threads() {
#ifdef _OPENMP
    return (int32_t)omp_get_max_threads();
#else
    return 1;
#endif
}
static float g_cpu_rvq_conf[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
static int32_t g_cpu_rvq_conf_q8[8] = {256, 256, 256, 256, 256, 256, 256, 256};

void parallax_cpu_set_rvq_conf_lut(const float* lut8) {
    if (!lut8) {
        for (int i = 0; i < 8; ++i) { g_cpu_rvq_conf[i] = 1.0f; g_cpu_rvq_conf_q8[i] = 256; }
        return;
    }
    for (int i = 0; i < 8; ++i) {
        float v = lut8[i];
        if (!(v >= 0.0f)) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        g_cpu_rvq_conf[i] = v;
        int32_t q = (int32_t)std::lround((double)v * 256.0);
        if (q < 0) q = 0;
        if (q > 256) q = 256;
        g_cpu_rvq_conf_q8[i] = q;
    }
}
#if defined(__AVX512BW__) || defined(__AVX2__)
int32_t parallax_cpu_dp_is_int16() { return 1; }
#else
int32_t parallax_cpu_dp_is_int16() { return 0; }
#endif

// =============================================================================
// 1. 32-WIDE AVX-512 INT16 (OR PORTABLE OPENMP) FUSED DUAL-CHANNEL 3-PHASE FSW DP
//    Supports bidirectional 3Di compositional bias via t_bias_flat (uint8, 0.02 nats/unit).
// =============================================================================
void fsw3_dual_int16_avx512(
    int32_t P,
    const int32_t* pair_q_idx,
    const int32_t* pair_t_idx,
    const int32_t* pair_q_off,
    const int32_t* pair_q_len,
    const int64_t* q_offsets,
    const uint8_t* q_aa_flat,
    const uint8_t* q_3di_flat,
    const float* q_alpha_flat,
    const float* q_bias_flat,
    const int64_t* t_offsets,
    const uint8_t* t_aa_flat,
    const uint8_t* t_3di_flat,
    const uint16_t* t_rvq_flat,
    const uint8_t* t_bias_flat,
    const float* rvq_cb_T,
    const float* b62_T,
    const float* m3di,
    float go,
    float ge,
    float fs,
    float stop_pen,
    float go_j,
    float ge_j,
    float fs_j,
    int32_t reverse_target,
    int32_t compute_jnt,
    const int8_t* q_3di_prof_flat,
    float* out_evo,
    float* out_jnt
) {
    if (P <= 0) return;
#ifdef __AVX512BW__
    constexpr float SC = 32.0f;
    constexpr float INV_SC = 1.0f / 32.0f;
    const int16_t i_go = (int16_t)std::lround(go * SC);
    const int16_t i_ge = (int16_t)std::lround(ge * SC);
    const int16_t i_fs = (int16_t)std::lround(fs * SC);
    const int16_t i_go_j = (int16_t)std::lround(go_j * SC);
    const int16_t i_ge_j = (int16_t)std::lround(ge_j * SC);
    const int16_t i_fs_j = (int16_t)std::lround(fs_j * SC);
    const int16_t i_stop = (int16_t)std::lround(stop_pen * SC);
    const int16_t i_unk = (int16_t)std::lround(-0.25f * SC);
    const int16_t NEG_INF = -16000;

    alignas(64) int16_t rvq_q[20 * 64];
    alignas(64) int16_t b62_q[20 * 20];
    alignas(64) int16_t m3d_q[20 * 20];
    for (int k = 0; k < 20 * 64; ++k) rvq_q[k] = (int16_t)std::lround(rvq_cb_T[k] * SC);
    for (int k = 0; k < 20 * 20; ++k) {
        b62_q[k] = (int16_t)std::lround(b62_T[k] * SC);
        m3d_q[k] = (int16_t)std::lround(m3di[k] * SC);
    }

    std::vector<int32_t> order(P);
    for (int32_t k = 0; k < P; ++k) order[k] = k;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        int64_t la = t_offsets[pair_t_idx[a] + 1] - t_offsets[pair_t_idx[a]];
        int64_t lb = t_offsets[pair_t_idx[b] + 1] - t_offsets[pair_t_idx[b]];
        if (la != lb) return la < lb;
        return pair_q_len[a] < pair_q_len[b];
    });

    int32_t n_groups = (P + 31) / 32;
    const bool has_tb = (t_bias_flat != nullptr);

    _parallax_parallel_chunks(n_groups, 4, [&](auto&& _next) {
        std::vector<int16_t> He_buf, Ie_buf, Hj_buf, Ij_buf;

        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t g = _b0; g < _b1; ++g) {
            int32_t base_k = g * 32;
            int32_t cnt = std::min(32, P - base_k);

            int64_t qs[32], ts[32];
            int32_t lq[32], lt[32];
            int32_t max_lq = 0, max_lt = 0;
            for (int lane = 0; lane < 32; ++lane) {
                int32_t k = order[base_k + (lane < cnt ? lane : 0)];
                int32_t qi = pair_q_idx[k], ti = pair_t_idx[k];
                qs[lane] = q_offsets[qi] + pair_q_off[k];
                int32_t raw_lq = (lane < cnt) ? pair_q_len[k] : 0;
                ts[lane] = t_offsets[ti];
                int32_t raw_lt = (lane < cnt) ? (int32_t)(t_offsets[ti + 1] - t_offsets[ti]) : 0;
                bool ok_lane = (raw_lq >= 3 && raw_lt >= 1);
                lq[lane] = ok_lane ? raw_lq : 0;
                lt[lane] = ok_lane ? raw_lt : 0;
                if (lq[lane] > max_lq) max_lq = lq[lane];
                if (lt[lane] > max_lt) max_lt = lt[lane];
            }

            if (max_lq < 3 || max_lt < 1) {
                for (int lane = 0; lane < cnt; ++lane) {
                    out_evo[order[base_k + lane]] = 0.0f;
                    if (compute_jnt) out_jnt[order[base_k + lane]] = 0.0f;
                }
                continue;
            }

            size_t row_stride = (size_t)(max_lt + 1) * 32;
            if (He_buf.size() < 8 * row_stride) {
                He_buf.resize(8 * row_stride); Ie_buf.resize(8 * row_stride);
                if (compute_jnt) { Hj_buf.resize(8 * row_stride); Ij_buf.resize(8 * row_stride); }
            }

            const __m512i v_zero = _mm512_setzero_si512();
            const __m512i v_neg = _mm512_set1_epi16(NEG_INF);
            const __m512i v_go = _mm512_set1_epi16(i_go);
            const __m512i v_ge = _mm512_set1_epi16(i_ge);
            const __m512i v_fs = _mm512_set1_epi16(i_fs);
            const __m512i v_go_j = _mm512_set1_epi16(i_go_j);
            const __m512i v_ge_j = _mm512_set1_epi16(i_ge_j);
            const __m512i v_fs_j = _mm512_set1_epi16(i_fs_j);

            for (int r = 0; r < 8; ++r) {
                int16_t* hre = He_buf.data() + r * row_stride;
                int16_t* ire = Ie_buf.data() + r * row_stride;
                for (int j = 0; j <= max_lt; ++j) {
                    _mm512_storeu_si512(hre + j * 32, v_zero);
                    _mm512_storeu_si512(ire + j * 32, v_neg);
                }
                if (compute_jnt) {
                    int16_t* hrj = Hj_buf.data() + r * row_stride;
                    int16_t* irj = Ij_buf.data() + r * row_stride;
                    for (int j = 0; j <= max_lt; ++j) {
                        _mm512_storeu_si512(hrj + j * 32, v_zero);
                        _mm512_storeu_si512(irj + j * 32, v_neg);
                    }
                }
            }

            __m512i v_best_e = v_zero, v_best_j = v_zero;
            alignas(64) int16_t se_arr[32], sj_arr[32];
            int32_t qa_l[32];
            const int16_t* rvq_row_l[32];
            const int16_t* b62_row_l[32];
            const int16_t* m3d_row_l[32];
            const int8_t* prof_row_l[32];
            int32_t al_q8[32], om_q8[32], bi_q[32];

            for (int i = 0; i < max_lq; ++i) {
                int cur = i & 7, im2 = (i - 2) & 7, im3 = (i - 3) & 7, im4 = (i - 4) & 7;
                bool has_m2 = i >= 2, has_m3 = i >= 3, has_m4 = i >= 4;

                for (int lane = 0; lane < 32; ++lane) {
                    if (i < lq[lane]) {
                        int64_t qp = qs[lane] + i;
                        int aa = q_aa_flat[qp];
                        qa_l[lane] = aa;
                        if (aa < 20) {
                            rvq_row_l[lane] = rvq_q + aa * 64;
                            b62_row_l[lane] = b62_q + aa * 20;
                        }
                        if (compute_jnt) {
                            const int q3_l = (int)(q_3di_flat[qp] & 0x1F);
                            m3d_row_l[lane] = (q3_l < 20) ? (m3d_q + q3_l * 20) : nullptr;
                            prof_row_l[lane] = (q_3di_prof_flat != nullptr) ? (q_3di_prof_flat + qp * 20) : nullptr;
                            int32_t aq = (int32_t)std::lround(q_alpha_flat[qp] * 256.0f);
                            al_q8[lane] = aq; (void)om_q8;
                            bi_q[lane] = (int32_t)std::lround(q_bias_flat[qp] * SC);
                        }
                    } else { qa_l[lane] = 22; }
                }

                int16_t* He_cur = He_buf.data() + cur * row_stride;
                int16_t* Ie_cur = Ie_buf.data() + cur * row_stride;
                const int16_t* He_m2 = He_buf.data() + im2 * row_stride;
                const int16_t* He_m3 = He_buf.data() + im3 * row_stride;
                const int16_t* He_m4 = He_buf.data() + im4 * row_stride;
                const int16_t* Ie_m3 = Ie_buf.data() + im3 * row_stride;
                __m512i v_Ee = v_neg, v_He_prev = v_zero;
                _mm512_storeu_si512(He_cur, v_zero);
                _mm512_storeu_si512(Ie_cur, v_neg);

                int16_t* Hj_cur = nullptr; int16_t* Ij_cur = nullptr;
                const int16_t* Hj_m2 = nullptr; const int16_t* Hj_m3 = nullptr;
                const int16_t* Hj_m4 = nullptr; const int16_t* Ij_m3 = nullptr;
                __m512i v_Ej = v_neg, v_Hj_prev = v_zero;
                if (compute_jnt) {
                    Hj_cur = Hj_buf.data() + cur * row_stride; Ij_cur = Ij_buf.data() + cur * row_stride;
                    Hj_m2 = Hj_buf.data() + im2 * row_stride; Hj_m3 = Hj_buf.data() + im3 * row_stride;
                    Hj_m4 = Hj_buf.data() + im4 * row_stride; Ij_m3 = Ij_buf.data() + im3 * row_stride;
                    _mm512_storeu_si512(Hj_cur, v_zero); _mm512_storeu_si512(Ij_cur, v_neg);
                }

                for (int j = 1; j <= max_lt; ++j) {
                    int jm1 = j - 1;
                    for (int lane = 0; lane < 32; ++lane) {
                        int aa = qa_l[lane];
                        if (aa < 22 && jm1 < lt[lane]) {
                            int64_t tj = reverse_target ? (ts[lane] + lt[lane] - 1 - jm1) : (ts[lane] + jm1);
                            int ta = t_aa_flat[tj];
                            if (aa == 20 || ta == 20) {
                                se_arr[lane] = i_stop; if (compute_jnt) sj_arr[lane] = i_stop;
                            } else if (aa >= 20 || ta >= 20) {
                                se_arr[lane] = i_unk; if (compute_jnt) sj_arr[lane] = i_unk;
                            } else {
                                uint16_t rc = t_rvq_flat[tj];
                                const int16_t* rr = rvq_row_l[lane];
                                int32_t rq8 = g_cpu_rvq_conf_q8[(t_3di_flat[tj] >> 5) & 7];
                                int32_t rvq_s = (int32_t)rr[rc & 15] + rr[16 + ((rc >> 4) & 15)]
                                    + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)];
                                if (rq8 < 256) {
                                    rvq_s = (rvq_s >= 0) ? ((rvq_s * rq8 + 128) >> 8) : -(((-rvq_s) * rq8 + 128) >> 8);
                                }
                                int32_t s_evo = (int32_t)b62_row_l[lane][ta] + rvq_s;
                                se_arr[lane] = (int16_t)s_evo;
                                if (compute_jnt) {
                                    int32_t aq = al_q8[lane];
                                    if (aq > 0) {
                                        int32_t bi = bi_q[lane];
                                        if (has_tb) {
                                            int32_t tb_q = ((int32_t)t_bias_flat[tj] * 41 + 32) >> 6;
                                            bi = (bi + tb_q + 1) >> 1;
                                        }
                                        uint8_t t3_raw = t_3di_flat[tj];
                                        int t3d = (int)(t3_raw & 0x1F);
                                        int32_t aq_eff = (aq * TCONF_SQRT_Q8[(t3_raw >> 5) & 7] + 128) >> 8;
                                        if (aq_eff > 256) aq_eff = 256;
                                        int32_t s3_raw = (t3d < 20) ? ((prof_row_l[lane] != nullptr) ? ((int32_t)prof_row_l[lane][t3d] << 1) : (int32_t)(m3d_row_l[lane] ? m3d_row_l[lane][t3d] : (int16_t)0)) : 0;
                                        int32_t s3 = s3_raw - bi;
                                        sj_arr[lane] = (int16_t)(((256 - aq_eff) * s_evo + aq_eff * s3 + 128) >> 8);
                                    } else { sj_arr[lane] = (int16_t)s_evo; }
                                }
                            }
                        } else {
                            se_arr[lane] = NEG_INF; if (compute_jnt) sj_arr[lane] = NEG_INF;
                        }
                    }

                    __m512i v_se = _mm512_load_si512(se_arr);
                    __m512i v_pme = v_zero;
                    if (has_m3) v_pme = _mm512_max_epi16(v_pme, _mm512_loadu_si512(He_m3 + jm1 * 32));
                    if (has_m2) v_pme = _mm512_max_epi16(v_pme, _mm512_subs_epi16(_mm512_loadu_si512(He_m2 + jm1 * 32), v_fs));
                    if (has_m4) v_pme = _mm512_max_epi16(v_pme, _mm512_subs_epi16(_mm512_loadu_si512(He_m4 + jm1 * 32), v_fs));
                    __m512i v_me = _mm512_adds_epi16(v_pme, v_se);
                    v_Ee = _mm512_max_epi16(_mm512_subs_epi16(v_He_prev, v_go), _mm512_subs_epi16(v_Ee, v_ge));
                    __m512i v_Ie = v_neg;
                    if (has_m3) v_Ie = _mm512_max_epi16(_mm512_subs_epi16(_mm512_loadu_si512(He_m3 + j * 32), v_go), _mm512_subs_epi16(_mm512_loadu_si512(Ie_m3 + j * 32), v_ge));
                    __m512i v_he = _mm512_max_epi16(v_zero, _mm512_max_epi16(v_me, _mm512_max_epi16(v_Ee, v_Ie)));
                    _mm512_storeu_si512(He_cur + j * 32, v_he);
                    _mm512_storeu_si512(Ie_cur + j * 32, v_Ie);
                    v_He_prev = v_he; v_best_e = _mm512_max_epi16(v_best_e, v_he);

                    if (compute_jnt) {
                        __m512i v_sj = _mm512_load_si512(sj_arr);
                        __m512i v_pmj = v_zero;
                        if (has_m3) v_pmj = _mm512_max_epi16(v_pmj, _mm512_loadu_si512(Hj_m3 + jm1 * 32));
                        if (has_m2) v_pmj = _mm512_max_epi16(v_pmj, _mm512_subs_epi16(_mm512_loadu_si512(Hj_m2 + jm1 * 32), v_fs_j));
                        if (has_m4) v_pmj = _mm512_max_epi16(v_pmj, _mm512_subs_epi16(_mm512_loadu_si512(Hj_m4 + jm1 * 32), v_fs_j));
                        __m512i v_mj = _mm512_adds_epi16(v_pmj, v_sj);
                        v_Ej = _mm512_max_epi16(_mm512_subs_epi16(v_Hj_prev, v_go_j), _mm512_subs_epi16(v_Ej, v_ge_j));
                        __m512i v_Ij = v_neg;
                        if (has_m3) v_Ij = _mm512_max_epi16(_mm512_subs_epi16(_mm512_loadu_si512(Hj_m3 + j * 32), v_go_j), _mm512_subs_epi16(_mm512_loadu_si512(Ij_m3 + j * 32), v_ge_j));
                        __m512i v_hj = _mm512_max_epi16(v_zero, _mm512_max_epi16(v_mj, _mm512_max_epi16(v_Ej, v_Ij)));
                        _mm512_storeu_si512(Hj_cur + j * 32, v_hj);
                        _mm512_storeu_si512(Ij_cur + j * 32, v_Ij);
                        v_Hj_prev = v_hj; v_best_j = _mm512_max_epi16(v_best_j, v_hj);
                    }
                }
            }

            alignas(64) int16_t be_arr[32], bj_arr[32];
            _mm512_store_si512(be_arr, v_best_e);
            if (compute_jnt) _mm512_store_si512(bj_arr, v_best_j);
            for (int lane = 0; lane < cnt; ++lane) {
                int32_t idx_o = order[base_k + lane];
                out_evo[idx_o] = (float)be_arr[lane] * INV_SC;
                if (compute_jnt) out_jnt[idx_o] = (float)bj_arr[lane] * INV_SC;
            }
        }
    });
#elif defined(__AVX2__)
    // 16-wide AVX2 int16 fused dual-channel 3-phase frameshift DP (OpenMP)
    // Runs on all modern x86-64 CPUs without AVX-512 (~5x-8x faster than scalar OpenMP!)
    constexpr float SC = 32.0f;
    constexpr float INV_SC = 1.0f / 32.0f;
    const int16_t i_go = (int16_t)std::lround(go * SC);
    const int16_t i_ge = (int16_t)std::lround(ge * SC);
    const int16_t i_fs = (int16_t)std::lround(fs * SC);
    const int16_t i_go_j = (int16_t)std::lround(go_j * SC);
    const int16_t i_ge_j = (int16_t)std::lround(ge_j * SC);
    const int16_t i_fs_j = (int16_t)std::lround(fs_j * SC);
    const int16_t i_stop = (int16_t)std::lround(stop_pen * SC);
    const int16_t i_unk = (int16_t)std::lround(-0.25f * SC);
    const int16_t NEG_INF = -16000;

    alignas(32) int16_t rvq_q[20 * 64];
    alignas(32) int16_t b62_q[20 * 20];
    alignas(32) int16_t m3d_q[20 * 20];
    for (int k = 0; k < 20 * 64; ++k) rvq_q[k] = (int16_t)std::lround(rvq_cb_T[k] * SC);
    for (int k = 0; k < 20 * 20; ++k) {
        b62_q[k] = (int16_t)std::lround(b62_T[k] * SC);
        m3d_q[k] = (int16_t)std::lround(m3di[k] * SC);
    }

    std::vector<int32_t> order(P);
    for (int32_t k = 0; k < P; ++k) order[k] = k;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        int64_t la = t_offsets[pair_t_idx[a] + 1] - t_offsets[pair_t_idx[a]];
        int64_t lb = t_offsets[pair_t_idx[b] + 1] - t_offsets[pair_t_idx[b]];
        if (la != lb) return la < lb;
        return pair_q_len[a] < pair_q_len[b];
    });

    int32_t n_groups = (P + 15) / 16;
    const bool has_tb = (t_bias_flat != nullptr);

    _parallax_parallel_chunks(n_groups, 4, [&](auto&& _next) {
        std::vector<int16_t> He_buf, Ie_buf, Hj_buf, Ij_buf;

        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t g = _b0; g < _b1; ++g) {
            int32_t base_k = g * 16;
            int32_t cnt = std::min(16, P - base_k);

            int64_t qs[16], ts[16];
            int32_t lq[16], lt[16];
            int32_t max_lq = 0, max_lt = 0;
            for (int lane = 0; lane < 16; ++lane) {
                int32_t k = order[base_k + (lane < cnt ? lane : 0)];
                int32_t qi = pair_q_idx[k], ti = pair_t_idx[k];
                qs[lane] = q_offsets[qi] + pair_q_off[k];
                int32_t raw_lq = (lane < cnt) ? pair_q_len[k] : 0;
                ts[lane] = t_offsets[ti];
                int32_t raw_lt = (lane < cnt) ? (int32_t)(t_offsets[ti + 1] - t_offsets[ti]) : 0;
                bool ok_lane = (raw_lq >= 3 && raw_lt >= 1);
                lq[lane] = ok_lane ? raw_lq : 0;
                lt[lane] = ok_lane ? raw_lt : 0;
                if (lq[lane] > max_lq) max_lq = lq[lane];
                if (lt[lane] > max_lt) max_lt = lt[lane];
            }

            if (max_lq < 3 || max_lt < 1) {
                for (int lane = 0; lane < cnt; ++lane) {
                    out_evo[order[base_k + lane]] = 0.0f;
                    if (compute_jnt) out_jnt[order[base_k + lane]] = 0.0f;
                }
                continue;
            }

            size_t row_stride = (size_t)(max_lt + 1) * 16;
            if (He_buf.size() < 8 * row_stride) {
                He_buf.resize(8 * row_stride); Ie_buf.resize(8 * row_stride);
                if (compute_jnt) { Hj_buf.resize(8 * row_stride); Ij_buf.resize(8 * row_stride); }
            }

            const __m256i v_zero = _mm256_setzero_si256();
            const __m256i v_neg = _mm256_set1_epi16(NEG_INF);
            const __m256i v_go = _mm256_set1_epi16(i_go);
            const __m256i v_ge = _mm256_set1_epi16(i_ge);
            const __m256i v_fs = _mm256_set1_epi16(i_fs);
            const __m256i v_go_j = _mm256_set1_epi16(i_go_j);
            const __m256i v_ge_j = _mm256_set1_epi16(i_ge_j);
            const __m256i v_fs_j = _mm256_set1_epi16(i_fs_j);

            for (int r = 0; r < 8; ++r) {
                int16_t* hre = He_buf.data() + r * row_stride;
                int16_t* ire = Ie_buf.data() + r * row_stride;
                for (int j = 0; j <= max_lt; ++j) {
                    _mm256_storeu_si256((__m256i*)(hre + j * 16), v_zero);
                    _mm256_storeu_si256((__m256i*)(ire + j * 16), v_neg);
                }
                if (compute_jnt) {
                    int16_t* hrj = Hj_buf.data() + r * row_stride;
                    int16_t* irj = Ij_buf.data() + r * row_stride;
                    for (int j = 0; j <= max_lt; ++j) {
                        _mm256_storeu_si256((__m256i*)(hrj + j * 16), v_zero);
                        _mm256_storeu_si256((__m256i*)(irj + j * 16), v_neg);
                    }
                }
            }

            __m256i v_best_e = v_zero, v_best_j = v_zero;
            alignas(32) int16_t se_arr[16], sj_arr[16];
            int32_t qa_l[16];
            const int16_t* rvq_row_l[16];
            const int16_t* b62_row_l[16];
            const int16_t* m3d_row_l[16];
            const int8_t* prof_row_l[16];
            int32_t al_q8[16], om_q8[16], bi_q[16];

            for (int i = 0; i < max_lq; ++i) {
                int cur = i & 7, im2 = (i - 2) & 7, im3 = (i - 3) & 7, im4 = (i - 4) & 7;
                bool has_m2 = i >= 2, has_m3 = i >= 3, has_m4 = i >= 4;

                for (int lane = 0; lane < 16; ++lane) {
                    if (i < lq[lane]) {
                        int64_t qp = qs[lane] + i;
                        int aa = q_aa_flat[qp];
                        qa_l[lane] = aa;
                        if (aa < 20) {
                            rvq_row_l[lane] = rvq_q + aa * 64;
                            b62_row_l[lane] = b62_q + aa * 20;
                        }
                        if (compute_jnt) {
                            const int q3_l = (int)(q_3di_flat[qp] & 0x1F);
                            m3d_row_l[lane] = (q3_l < 20) ? (m3d_q + q3_l * 20) : nullptr;
                            prof_row_l[lane] = (q_3di_prof_flat != nullptr) ? (q_3di_prof_flat + qp * 20) : nullptr;
                            int32_t aq = (int32_t)std::lround(q_alpha_flat[qp] * 256.0f);
                            al_q8[lane] = aq; (void)om_q8;
                            bi_q[lane] = (int32_t)std::lround(q_bias_flat[qp] * SC);
                        }
                    } else { qa_l[lane] = 22; }
                }

                int16_t* He_cur = He_buf.data() + cur * row_stride;
                int16_t* Ie_cur = Ie_buf.data() + cur * row_stride;
                const int16_t* He_m2 = He_buf.data() + im2 * row_stride;
                const int16_t* He_m3 = He_buf.data() + im3 * row_stride;
                const int16_t* He_m4 = He_buf.data() + im4 * row_stride;
                const int16_t* Ie_m3 = Ie_buf.data() + im3 * row_stride;
                __m256i v_Ee = v_neg, v_He_prev = v_zero;
                _mm256_storeu_si256((__m256i*)He_cur, v_zero);
                _mm256_storeu_si256((__m256i*)Ie_cur, v_neg);

                int16_t* Hj_cur = nullptr; int16_t* Ij_cur = nullptr;
                const int16_t* Hj_m2 = nullptr; const int16_t* Hj_m3 = nullptr;
                const int16_t* Hj_m4 = nullptr; const int16_t* Ij_m3 = nullptr;
                __m256i v_Ej = v_neg, v_Hj_prev = v_zero;
                if (compute_jnt) {
                    Hj_cur = Hj_buf.data() + cur * row_stride; Ij_cur = Ij_buf.data() + cur * row_stride;
                    Hj_m2 = Hj_buf.data() + im2 * row_stride; Hj_m3 = Hj_buf.data() + im3 * row_stride;
                    Hj_m4 = Hj_buf.data() + im4 * row_stride; Ij_m3 = Ij_buf.data() + im3 * row_stride;
                    _mm256_storeu_si256((__m256i*)Hj_cur, v_zero); _mm256_storeu_si256((__m256i*)Ij_cur, v_neg);
                }

                for (int j = 1; j <= max_lt; ++j) {
                    int jm1 = j - 1;
                    for (int lane = 0; lane < 16; ++lane) {
                        int aa = qa_l[lane];
                        if (aa < 22 && jm1 < lt[lane]) {
                            int64_t tj = reverse_target ? (ts[lane] + lt[lane] - 1 - jm1) : (ts[lane] + jm1);
                            int ta = t_aa_flat[tj];
                            if (aa == 20 || ta == 20) {
                                se_arr[lane] = i_stop; if (compute_jnt) sj_arr[lane] = i_stop;
                            } else if (aa >= 20 || ta >= 20) {
                                se_arr[lane] = i_unk; if (compute_jnt) sj_arr[lane] = i_unk;
                            } else {
                                uint16_t rc = t_rvq_flat[tj];
                                const int16_t* rr = rvq_row_l[lane];
                                int32_t rq8 = g_cpu_rvq_conf_q8[(t_3di_flat[tj] >> 5) & 7];
                                int32_t rvq_s = (int32_t)rr[rc & 15] + rr[16 + ((rc >> 4) & 15)]
                                    + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)];
                                if (rq8 < 256) {
                                    rvq_s = (rvq_s >= 0) ? ((rvq_s * rq8 + 128) >> 8) : -(((-rvq_s) * rq8 + 128) >> 8);
                                }
                                int32_t s_evo = (int32_t)b62_row_l[lane][ta] + rvq_s;
                                se_arr[lane] = (int16_t)s_evo;
                                if (compute_jnt) {
                                    int32_t aq = al_q8[lane];
                                    if (aq > 0) {
                                        int32_t bi = bi_q[lane];
                                        if (has_tb) {
                                            int32_t tb_q = ((int32_t)t_bias_flat[tj] * 41 + 32) >> 6;
                                            bi = (bi + tb_q + 1) >> 1;
                                        }
                                        uint8_t t3_raw = t_3di_flat[tj];
                                        int t3d = (int)(t3_raw & 0x1F);
                                        int32_t aq_eff = (aq * TCONF_SQRT_Q8[(t3_raw >> 5) & 7] + 128) >> 8;
                                        if (aq_eff > 256) aq_eff = 256;
                                        int32_t s3_raw = (t3d < 20) ? ((prof_row_l[lane] != nullptr) ? ((int32_t)prof_row_l[lane][t3d] << 1) : (int32_t)(m3d_row_l[lane] ? m3d_row_l[lane][t3d] : (int16_t)0)) : 0;
                                        int32_t s3 = s3_raw - bi;
                                        sj_arr[lane] = (int16_t)(((256 - aq_eff) * s_evo + aq_eff * s3 + 128) >> 8);
                                    } else { sj_arr[lane] = (int16_t)s_evo; }
                                }
                            }
                        } else {
                            se_arr[lane] = NEG_INF; if (compute_jnt) sj_arr[lane] = NEG_INF;
                        }
                    }

                    __m256i v_se = _mm256_load_si256((const __m256i*)se_arr);
                    __m256i v_pme = v_zero;
                    if (has_m3) v_pme = _mm256_max_epi16(v_pme, _mm256_loadu_si256((const __m256i*)(He_m3 + jm1 * 16)));
                    if (has_m2) v_pme = _mm256_max_epi16(v_pme, _mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(He_m2 + jm1 * 16)), v_fs));
                    if (has_m4) v_pme = _mm256_max_epi16(v_pme, _mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(He_m4 + jm1 * 16)), v_fs));
                    __m256i v_me = _mm256_adds_epi16(v_pme, v_se);
                    v_Ee = _mm256_max_epi16(_mm256_subs_epi16(v_He_prev, v_go), _mm256_subs_epi16(v_Ee, v_ge));
                    __m256i v_Ie = v_neg;
                    if (has_m3) v_Ie = _mm256_max_epi16(_mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(He_m3 + j * 16)), v_go), _mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(Ie_m3 + j * 16)), v_ge));
                    __m256i v_he = _mm256_max_epi16(v_zero, _mm256_max_epi16(v_me, _mm256_max_epi16(v_Ee, v_Ie)));
                    _mm256_storeu_si256((__m256i*)(He_cur + j * 16), v_he);
                    _mm256_storeu_si256((__m256i*)(Ie_cur + j * 16), v_Ie);
                    v_He_prev = v_he; v_best_e = _mm256_max_epi16(v_best_e, v_he);

                    if (compute_jnt) {
                        __m256i v_sj = _mm256_load_si256((const __m256i*)sj_arr);
                        __m256i v_pmj = v_zero;
                        if (has_m3) v_pmj = _mm256_max_epi16(v_pmj, _mm256_loadu_si256((const __m256i*)(Hj_m3 + jm1 * 16)));
                        if (has_m2) v_pmj = _mm256_max_epi16(v_pmj, _mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(Hj_m2 + jm1 * 16)), v_fs_j));
                        if (has_m4) v_pmj = _mm256_max_epi16(v_pmj, _mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(Hj_m4 + jm1 * 16)), v_fs_j));
                        __m256i v_mj = _mm256_adds_epi16(v_pmj, v_sj);
                        v_Ej = _mm256_max_epi16(_mm256_subs_epi16(v_Hj_prev, v_go_j), _mm256_subs_epi16(v_Ej, v_ge_j));
                        __m256i v_Ij = v_neg;
                        if (has_m3) v_Ij = _mm256_max_epi16(_mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(Hj_m3 + j * 16)), v_go_j), _mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(Ij_m3 + j * 16)), v_ge_j));
                        __m256i v_hj = _mm256_max_epi16(v_zero, _mm256_max_epi16(v_mj, _mm256_max_epi16(v_Ej, v_Ij)));
                        _mm256_storeu_si256((__m256i*)(Hj_cur + j * 16), v_hj);
                        _mm256_storeu_si256((__m256i*)(Ij_cur + j * 16), v_Ij);
                        v_Hj_prev = v_hj; v_best_j = _mm256_max_epi16(v_best_j, v_hj);
                    }
                }
            }

            alignas(32) int16_t be_arr[16], bj_arr[16];
            _mm256_store_si256((__m256i*)be_arr, v_best_e);
            if (compute_jnt) _mm256_store_si256((__m256i*)bj_arr, v_best_j);
            for (int lane = 0; lane < cnt; ++lane) {
                int32_t idx_o = order[base_k + lane];
                out_evo[idx_o] = (float)be_arr[lane] * INV_SC;
                if (compute_jnt) out_jnt[idx_o] = (float)bj_arr[lane] * INV_SC;
            }
        }
    });
#else
    const bool has_tb = (t_bias_flat != nullptr);
    _parallax_parallel_chunks(P, 8, [&](auto&& _next) {
        std::vector<float> He, Ie, Hj, Ij;
        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t k = _b0; k < _b1; ++k) {
            int32_t qi = pair_q_idx[k], ti = pair_t_idx[k];
            int64_t qs = q_offsets[qi] + pair_q_off[k];
            int32_t Lq = pair_q_len[k];
            int64_t ts = t_offsets[ti];
            int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
            if (Lq < 3 || Lt < 1) { out_evo[k] = 0.0f; if (compute_jnt) out_jnt[k] = 0.0f; continue; }
            size_t rs = (size_t)(Lt + 1);
            if (He.size() < 8 * rs) {
                He.resize(8 * rs); Ie.resize(8 * rs);
                if (compute_jnt) { Hj.resize(8 * rs); Ij.resize(8 * rs); }
            }
            std::fill(He.begin(), He.begin() + 8 * rs, 0.0f);
            std::fill(Ie.begin(), Ie.begin() + 8 * rs, -1e9f);
            if (compute_jnt) {
                std::fill(Hj.begin(), Hj.begin() + 8 * rs, 0.0f);
                std::fill(Ij.begin(), Ij.begin() + 8 * rs, -1e9f);
            }
            float best_e = 0.0f, best_j = 0.0f;
            for (int32_t i = 0; i < Lq; ++i) {
                int cur = i & 7, im2 = (i - 2) & 7, im3 = (i - 3) & 7, im4 = (i - 4) & 7;
                int aa = q_aa_flat[qs + i];
                float al = compute_jnt ? q_alpha_flat[qs + i] : 0.0f;
                float qbi = compute_jnt ? q_bias_flat[qs + i] : 0.0f;
                const float* rr = (aa < 20) ? (rvq_cb_T + aa * 64) : nullptr;
                const float* br = (aa < 20) ? (b62_T + aa * 20) : nullptr;
                const int q3_i = (int)(q_3di_flat[qs + i] & 0x1F);
                const float* mr = (compute_jnt && al > 0.0f && q3_i < 20) ? (m3di + q3_i * 20) : nullptr;
                const int8_t* pr = (compute_jnt && al > 0.0f && q_3di_prof_flat != nullptr) ? (q_3di_prof_flat + (qs + i) * 20) : nullptr;
                float Ee = -1e9f, Ej = -1e9f;
                He[cur * rs] = 0.0f; Ie[cur * rs] = -1e9f;
                if (compute_jnt) { Hj[cur * rs] = 0.0f; Ij[cur * rs] = -1e9f; }
                for (int32_t j = 1; j <= Lt; ++j) {
                    int32_t jm1 = j - 1;
                    int64_t tj = reverse_target ? (ts + Lt - 1 - jm1) : (ts + jm1);
                    float se, sj;
                    int ta = t_aa_flat[tj];
                    if (aa == 20 || ta == 20) { se = stop_pen; sj = stop_pen; }
                    else if (aa >= 20 || ta >= 20) { se = -0.25f; sj = -0.25f; }
                    else {
                        uint16_t rc = t_rvq_flat[tj];
                        float rg = g_cpu_rvq_conf[(t_3di_flat[tj] >> 5) & 7];
                        se = br[ta] + rg * (rr[rc & 15] + rr[16 + ((rc >> 4) & 15)]
                           + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)]);
                        if (compute_jnt && al > 0.0f) {
                            uint8_t t3_raw = t_3di_flat[tj];
                            int t3d = (int)(t3_raw & 0x1F);
                            float al_eff = std::min(1.0f, al * TCONF_SQRT_LUT[(t3_raw >> 5) & 7]);
                            float s3_v = (t3d < 20) ? ((pr != nullptr) ? ((float)pr[t3d] * 0.0625f) : ((mr != nullptr) ? mr[t3d] : 0.0f)) : 0.0f;
                            float bi = has_tb ? (0.5f * (qbi + (float)t_bias_flat[tj] * 0.02f)) : qbi;
                            sj = (1.0f - al_eff) * se + al_eff * (s3_v - bi);
                        } else sj = se;
                    }

                    float pme = 0.0f;
                    if (i >= 3) pme = std::max(pme, He[im3 * rs + jm1]);
                    if (i >= 2) pme = std::max(pme, He[im2 * rs + jm1] - fs);
                    if (i >= 4) pme = std::max(pme, He[im4 * rs + jm1] - fs);
                    Ee = std::max(He[cur * rs + jm1] - go, Ee - ge);
                    float Iev = (i >= 3) ? std::max(He[im3 * rs + j] - go, Ie[im3 * rs + j] - ge) : -1e9f;
                    float hev = std::max(0.0f, std::max(pme + se, std::max(Ee, Iev)));
                    He[cur * rs + j] = hev; Ie[cur * rs + j] = Iev;
                    if (hev > best_e) best_e = hev;

                    if (compute_jnt) {
                        float pmj = 0.0f;
                        if (i >= 3) pmj = std::max(pmj, Hj[im3 * rs + jm1]);
                        if (i >= 2) pmj = std::max(pmj, Hj[im2 * rs + jm1] - fs_j);
                        if (i >= 4) pmj = std::max(pmj, Hj[im4 * rs + jm1] - fs_j);
                        Ej = std::max(Hj[cur * rs + jm1] - go_j, Ej - ge_j);
                        float Ijv = (i >= 3) ? std::max(Hj[im3 * rs + j] - go_j, Ij[im3 * rs + j] - ge_j) : -1e9f;
                        float hjv = std::max(0.0f, std::max(pmj + sj, std::max(Ej, Ijv)));
                        Hj[cur * rs + j] = hjv; Ij[cur * rs + j] = Ijv;
                        if (hjv > best_j) best_j = hjv;
                    }
                }
            }
            out_evo[k] = best_e; if (compute_jnt) out_jnt[k] = best_j;
        }
    });
#endif
}

// =============================================================================
// 2. UNGAPPED DIAGONAL EXTENSION (BIDIRECTIONAL compBias) + UNIFIED PREFILTER
// =============================================================================



// Exact float32 dual-channel DP supporting BOTH q_stride=3 (blastx 2-strand frameshift DAG)
// and q_stride=1 (blastp native protein Smith-Waterman, 3x fewer DP cells, zero frameshift overhead).
// Also used to rescore rare int16/fp16-saturated alignments cleanly in float32 (zero score cap).
void fsw3_dual_fp32_scalar_cpp(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat,
    const uint16_t* t_rvq_flat, const uint8_t* t_bias_flat,
    const float* rvq_cb, const float* b62, const float* m3di,
    float go, float ge, float fs, float stop_pen,
    float go_j, float ge_j, float fs_j,
    int32_t reverse_target, int32_t compute_jnt, int32_t q_stride,
    const int8_t* q_3di_prof_flat,
    float* out_e, float* out_j
) {
    if (P <= 0) return;
    const bool has_tb = (t_bias_flat != nullptr);
    const int32_t qs_step = (q_stride == 1) ? 1 : 3;
    const int32_t ring_sz = (qs_step == 1) ? 2 : 8;
    const int32_t ring_mask = ring_sz - 1;
    _parallax_parallel_chunks(P, 8, [&](auto&& _next) {
        std::vector<float> He, Ie, Hj, Ij;
        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t k = _b0; k < _b1; ++k) {
            int32_t qi = pair_q_idx[k], ti = pair_t_idx[k];
            int64_t qs = q_offsets[qi] + pair_q_off[k];
            int32_t Lq = pair_q_len[k];
            int64_t ts = t_offsets[ti], te = t_offsets[ti + 1];
            int32_t Lt = (int32_t)(te - ts);
            if (Lq < qs_step || Lt <= 0) { out_e[k] = 0.0f; if (compute_jnt) out_j[k] = 0.0f; continue; }
            int32_t stride = Lt + 1;
            if ((int32_t)He.size() < ring_sz * stride) {
                He.resize(ring_sz * stride); Ie.resize(ring_sz * stride);
                if (compute_jnt) { Hj.resize(ring_sz * stride); Ij.resize(ring_sz * stride); }
            }
            std::fill(He.begin(), He.begin() + ring_sz * stride, 0.0f);
            std::fill(Ie.begin(), Ie.begin() + ring_sz * stride, -1e9f);
            if (compute_jnt) {
                std::fill(Hj.begin(), Hj.begin() + ring_sz * stride, 0.0f);
                std::fill(Ij.begin(), Ij.begin() + ring_sz * stride, -1e9f);
            }
            float best_e = 0.0f, best_j = 0.0f;
            for (int32_t i = 0; i < Lq; ++i) {
                int32_t r0 = (i + 4) & ring_mask;
                float* Hec = He.data() + r0 * stride; float* Iec = Ie.data() + r0 * stride;
                float* Hep1 = He.data() + ((i + 4 - qs_step) & ring_mask) * stride;
                float* Iep1 = Ie.data() + ((i + 4 - qs_step) & ring_mask) * stride;
                float* Hep2 = (qs_step == 3) ? (He.data() + ((i + 2) & ring_mask) * stride) : nullptr;
                float* Hep4 = (qs_step == 3) ? (He.data() + (i & ring_mask) * stride) : nullptr;
                float* Hjc = compute_jnt ? (Hj.data() + r0 * stride) : nullptr;
                float* Ijc = compute_jnt ? (Ij.data() + r0 * stride) : nullptr;
                float* Hjp1 = compute_jnt ? (Hj.data() + ((i + 4 - qs_step) & ring_mask) * stride) : nullptr;
                float* Ijp1 = compute_jnt ? (Ij.data() + ((i + 4 - qs_step) & ring_mask) * stride) : nullptr;
                float* Hjp2 = (compute_jnt && qs_step == 3) ? (Hj.data() + ((i + 2) & ring_mask) * stride) : nullptr;
                float* Hjp4 = (compute_jnt && qs_step == 3) ? (Hj.data() + (i & ring_mask) * stride) : nullptr;

                Hec[0] = 0.0f; Iec[0] = -1e9f;
                if (compute_jnt) { Hjc[0] = 0.0f; Ijc[0] = -1e9f; }
                int qa = q_aa_flat[qs + i];
                int q3 = q_3di_flat[qs + i] & 0x1F;
                float al = q_alpha_flat[qs + i], qb = q_bias_flat[qs + i];
                const int8_t* pr = (compute_jnt && al > 0.0f && q_3di_prof_flat != nullptr) ? (q_3di_prof_flat + (qs + i) * 20) : nullptr;
                float Ee = -1e9f, Ej = -1e9f;

                for (int32_t j = 1; j <= Lt; ++j) {
                    int64_t tpos = reverse_target ? (te - j) : (ts + j - 1);
                    int ta = t_aa_flat[tpos];
                    float se, sj;
                    if (qa == 20 || ta == 20) { se = stop_pen; sj = stop_pen; }
                    else if (qa >= 20 || ta >= 20) { se = -0.25f; sj = -0.25f; }
                    else {
                        uint16_t rc = t_rvq_flat[tpos];
                        float rg = g_cpu_rvq_conf[(t_3di_flat[tpos] >> 5) & 7];
                        se = b62[ta * 20 + qa]
                           + rg * (rvq_cb[(rc & 15) * 20 + qa]
                           + rvq_cb[(16 + ((rc >> 4) & 15)) * 20 + qa]
                           + rvq_cb[(32 + ((rc >> 8) & 15)) * 20 + qa]
                           + rvq_cb[(48 + ((rc >> 12) & 15)) * 20 + qa]);
                        if (compute_jnt && al > 0.0f) {
                            uint8_t t3_raw = t_3di_flat[tpos];
                            int t3d = (int)(t3_raw & 0x1F);
                            float al_eff = std::min(1.0f, al * TCONF_SQRT_LUT[(t3_raw >> 5) & 7]);
                            float s3_v = (t3d < 20) ? ((pr != nullptr) ? ((float)pr[t3d] * 0.0625f) : ((q3 < 20) ? m3di[q3 * 20 + t3d] : 0.0f)) : 0.0f;
                            float bv = has_tb ? (0.5f * (qb + (float)t_bias_flat[tpos] * 0.02f)) : qb;
                            sj = (1.0f - al_eff) * se + al_eff * (s3_v - bv);
                        } else sj = se;
                    }
                    float me = Hep1[j - 1];
                    if (qs_step == 3) {
                        me = std::max(me, std::max(Hep2[j - 1] - fs, Hep4[j - 1] - fs));
                    }
                    me += se;
                    float ie = std::max(Hep1[j] - go, Iep1[j] - ge);
                    Ee = std::max(Hec[j - 1] - go, Ee - ge);
                    float he = std::max(0.0f, std::max(me, std::max(ie, Ee)));
                    Hec[j] = he; Iec[j] = ie;
                    if (he > best_e) best_e = he;
                    if (compute_jnt) {
                        float mj = Hjp1[j - 1];
                        if (qs_step == 3) {
                            mj = std::max(mj, std::max(Hjp2[j - 1] - fs_j, Hjp4[j - 1] - fs_j));
                        }
                        mj += sj;
                        float ij = std::max(Hjp1[j] - go_j, Ijp1[j] - ge_j);
                        Ej = std::max(Hjc[j - 1] - go_j, Ej - ge_j);
                        float hj = std::max(0.0f, std::max(mj, std::max(ij, Ej)));
                        Hjc[j] = hj; Ijc[j] = ij;
                        if (hj > best_j) best_j = hj;
                    }
                }
            }
            out_e[k] = best_e;
            if (compute_jnt) out_j[k] = best_j;
        }
    });
}

// =============================================================================
// 2. UNIFIED 1-HIT DUAL-ALPHABET PREFILTER & TRANSIENT C++ SEED BUILDER (ABI v8)
//    Supports DB-scaled seed weights w_m11 in {6,7,8}, w_3di in {5,6}, uint32_t
//    target positions (zero 65535 clamp), both blastx (q_stride=3) and blastp
//    (q_stride=1), and exact 2-pass order-independent (b1, b2) accumulation.
// =============================================================================

static inline uint32_t _hash_seed_u64(uint64_t x, uint32_t n_keys) {
    // SplitMix64 finalizer -> uniform bucket index in [0, n_keys)
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return ((n_keys & (n_keys - 1u)) == 0u) ? (uint32_t)(x & (uint64_t)(n_keys - 1u)) : (uint32_t)(x % (uint64_t)n_keys);
}

// Compute exact seed bucket key for table `tbl` (0..3: M11 spaced shapes, 4..5: 3Di shapes)
// at target AA array `t_aa`/`t_3di` (stride=1) or query array (stride=q_stride).
// Returns -1 if any care position is out of bounds or invalid (AA >= 20).
static inline int32_t _seed_key_aa(
    const uint8_t* aa, const uint8_t* aa2m11, int32_t pos, int32_t len,
    int32_t step, int32_t tbl, int32_t w_m11, int32_t n_m11_keys
) {
    // 4 spaced-seed offset patterns (care positions) for weight w in {6, 7, 8}:
    //   tbl 0: contiguous 111111[1[1]]
    //   tbl 1: 1101111[1[1]]   (gap at +2)
    //   tbl 2: 1110111[1[1]]   (gap at +3)
    //   tbl 3: 11010111[1[1]]  (gaps at +2, +4)
    static const int8_t OFF[4][8] = {
        {0, 1, 2, 3, 4, 5, 6, 7},
        {0, 1, 3, 4, 5, 6, 7, 8},
        {0, 1, 2, 4, 5, 6, 7, 8},
        {0, 1, 3, 5, 6, 7, 8, 9},
    };
    const int8_t* o = OFF[tbl];
    int32_t span = (int32_t)o[w_m11 - 1] * step;
    if (pos + span >= len) return -1;
    uint64_t key = 0;
    for (int32_t c = 0; c < w_m11; ++c) {
        uint8_t a = aa[pos + (int32_t)o[c] * step];
        if (a >= 20) return -1;
        key = key * 11ULL + (uint64_t)aa2m11[a];
    }
    if (w_m11 == 6 && n_m11_keys == 1771561) return (int32_t)key;
    return (int32_t)_hash_seed_u64(key ^ ((uint64_t)tbl * 0x517cc1b727220a95ULL), (uint32_t)n_m11_keys);
}

static inline int32_t _seed_key_3di(
    const uint8_t* aa, const uint8_t* s3d, int32_t pos, int32_t len,
    int32_t step, int32_t tbl, int32_t w_3di, int32_t n_3di_keys
) {
    // tbl 4: contiguous 11111[1] ; tbl 5: spaced 110111[1] (gap at +2)
    static const int8_t OFF3[2][6] = {
        {0, 1, 2, 3, 4, 5},
        {0, 1, 3, 4, 5, 6},
    };
    const int8_t* o = OFF3[tbl - 4];
    int32_t span = (int32_t)o[w_3di - 1] * step;
    if (pos + span >= len) return -1;
    uint64_t key = 0;
    for (int32_t c = 0; c < w_3di; ++c) {
        int32_t p = pos + (int32_t)o[c] * step;
        uint8_t s3_v = s3d[p] & 0x1F;
        if (aa[p] >= 20 || s3_v >= 20) return -1;
        key = key * 20ULL + (uint64_t)s3_v;
    }
    if (w_3di == 5 && n_3di_keys == 3200000) return (int32_t)key;
    return (int32_t)_hash_seed_u64(key ^ ((uint64_t)tbl * 0x9e3779b97f4a7c15ULL), (uint32_t)n_3di_keys);
}

// Deterministic content-hash inverse-DF retention: p = max_df / c_glob (exact integer math,
// continuous at c_glob == max_df, zero new constants, 1b==Nb==shufNb permutation invariant).
static inline uint64_t _splitmix64_csr(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
static inline uint64_t _target_digest64_csr(const uint8_t* aa, const uint8_t* s3, int32_t Lt) {
    uint64_t h = 0xCBF29CE484222325ULL ^ (uint64_t)(uint32_t)Lt;
    for (int32_t p = 0; p < Lt; ++p) {
        uint64_t b = (uint64_t)aa[p] | ((uint64_t)(s3[p] & 0x1Fu) << 8);
        h ^= b;
        h *= 0x100000001B3ULL;
    }
    return _splitmix64_csr(h);
}
static inline uint32_t _inv_df_keep_u32_csr(int64_t c_glob, int64_t max_df) {
    if (max_df <= 0 || c_glob <= max_df) return 0xFFFFFFFFu;
    uint64_t r = ((uint64_t)max_df << 32) / (uint64_t)c_glob;
    if (r >= 0xFFFFFFFFULL) return 0xFFFFFFFFu;
    return (r == 0ULL) ? 1u : (uint32_t)r;
}
static inline bool _keep_over_df_occ_csr(uint64_t seq_h, int32_t pos, int32_t key, uint32_t thr_u32) {
    if (thr_u32 == 0xFFFFFFFFu) return true;
    if (thr_u32 == 0u) return false;
    uint64_t h = _splitmix64_csr(
        seq_h ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)(uint32_t)key * 0xBF58476D1CE4E5B9ULL)
    );
    return (uint32_t)(h >> 32) < thr_u32;
}

static inline void _ext_flank_syms(
    const uint8_t* aa, const uint8_t* s3d, const uint8_t* aa2m11,
    int32_t pos, int32_t len, int32_t step, int32_t tbl, int32_t w_m11, int32_t w_3di,
    int32_t& e1, int32_t& e2
) {
    static const int8_t OFF[4][8] = {
        {0, 1, 2, 3, 4, 5, 6, 7},
        {0, 1, 3, 4, 5, 6, 7, 8},
        {0, 1, 2, 4, 5, 6, 7, 8},
        {0, 1, 3, 5, 6, 7, 8, 9},
    };
    static const int8_t OFF3[2][6] = {
        {0, 1, 2, 3, 4, 5},
        {0, 1, 3, 4, 5, 6},
    };
    const int32_t p2 = pos - step;
    if (tbl < 4) {
        const int32_t p1 = pos + ((int32_t)OFF[tbl][w_m11 - 1] + 1) * step;
        e1 = (p1 < len && aa[p1] < 20) ? (int32_t)aa2m11[aa[p1]] : 11;
        e2 = (p2 >= 0 && aa[p2] < 20) ? (int32_t)aa2m11[aa[p2]] : 11;
    } else {
        const int32_t p1 = pos + ((int32_t)OFF3[tbl - 4][w_3di - 1] + 1) * step;
        uint8_t s1 = (p1 < len && aa[p1] < 20) ? (uint8_t)(s3d[p1] & 0x1Fu) : 20u;
        uint8_t s2 = (p2 >= 0 && aa[p2] < 20) ? (uint8_t)(s3d[p2] & 0x1Fu) : 20u;
        e1 = (s1 < 20u) ? (int32_t)s1 : 20;
        e2 = (s2 < 20u) ? (int32_t)s2 : 20;
    }
}

static inline int32_t _resolve_ext_key(
    int32_t k0, int32_t e1, int32_t e2, int32_t n_base, int32_t alpha,
    const int32_t* l1_id, int32_t m1, const int32_t* l2_id, int32_t m2
) {
    if (k0 < 0 || l1_id == nullptr || m1 <= 0) return k0;
    const int32_t id1 = l1_id[k0];
    if (id1 < 0) return k0;
    const int32_t u = id1 * alpha + e1;
    if (l2_id != nullptr && m2 > 0) {
        const int32_t id2 = l2_id[u];
        if (id2 >= 0) return n_base + m1 * alpha + id2 * alpha + e2;
    }
    return n_base + u;
}

void count_ext_seed_level_cpp(
    int32_t n_targets,
    const int64_t* t_offsets, const uint8_t* t_aa, const uint8_t* t_3di, const uint8_t* aa2m11,
    int32_t tbl, int32_t w_m11, int32_t n_m11_keys, int32_t w_3di, int32_t n_3di_keys,
    int32_t stride, const int32_t* l1_id, int32_t m1, const int32_t* l2_id, int32_t m2,
    int32_t level, int64_t* counts_out
) {
    const int32_t alpha = (tbl < 4) ? 12 : 21;
    const int32_t out_n = (level == 1) ? (m1 * alpha) : (m2 * alpha);
    if (out_n <= 0 || n_targets <= 0 || l1_id == nullptr) return;
    const int32_t st = (stride < 1) ? 1 : stride;
    std::vector<std::atomic<int64_t>> cnt((size_t)out_n);
    for (int32_t i = 0; i < out_n; ++i) cnt[i].store(0, std::memory_order_relaxed);
    _parallax_parallel_chunks(n_targets, 256, [&](auto&& _next) {
        int32_t _b0, _b1; while (_next(_b0, _b1))
        for (int32_t ti = _b0; ti < _b1; ++ti) {
            int64_t ts = t_offsets[ti]; int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
            const uint8_t* aa = t_aa + ts; const uint8_t* s3 = t_3di + ts;
            for (int32_t pos = 0; pos < Lt; pos += st) {
                int32_t k0 = (tbl < 4)
                    ? _seed_key_aa(aa, aa2m11, pos, Lt, 1, tbl, w_m11, n_m11_keys)
                    : _seed_key_3di(aa, s3, pos, Lt, 1, tbl, w_3di, n_3di_keys);
                if (k0 < 0) continue;
                int32_t id1 = l1_id[k0];
                if (id1 < 0) continue;
                int32_t e1, e2;
                _ext_flank_syms(aa, s3, aa2m11, pos, Lt, 1, tbl, w_m11, w_3di, e1, e2);
                int32_t u = id1 * alpha + e1;
                if (level == 1) {
                    cnt[(size_t)u].fetch_add(1, std::memory_order_relaxed);
                } else if (l2_id != nullptr) {
                    int32_t id2 = l2_id[u];
                    if (id2 >= 0) cnt[(size_t)(id2 * alpha + e2)].fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    });
    for (int32_t i = 0; i < out_n; ++i) counts_out[i] = cnt[(size_t)i].load(std::memory_order_relaxed);
}

int64_t build_block_seed_csr_ext_cpp(
    int32_t n_targets,
    const int64_t* t_offsets, const uint8_t* t_aa, const uint8_t* t_3di, const uint8_t* aa2m11,
    int32_t tbl, int32_t w_m11, int32_t n_m11_keys, int32_t w_3di, int32_t n_3di_keys,
    int32_t stride, int64_t max_df, int32_t mode,
    int64_t* indptr, uint32_t* pt, uint32_t* pp,
    const int64_t* global_df, uint32_t* thr_io,
    const int32_t* l1_id, int32_t m1, const int32_t* l2_id, int32_t m2
) {
    const int32_t n_base = (tbl < 4) ? n_m11_keys : n_3di_keys;
    const int32_t alpha = (tbl < 4) ? 12 : 21;
    const int32_t n_keys = n_base + (m1 > 0 ? m1 * alpha : 0) + (m2 > 0 ? m2 * alpha : 0);
    const int32_t st = (stride < 1) ? 1 : stride;
    auto build_digests = [&]() {
        std::vector<uint64_t> dh((size_t)std::max<int32_t>(0, n_targets), 0ULL);
        _parallax_parallel_chunks(n_targets, 256, [&](auto&& _next) {
            int32_t _b0, _b1; while (_next(_b0, _b1))
            for (int32_t ti = _b0; ti < _b1; ++ti) {
                int64_t ts = t_offsets[ti]; int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
                dh[(size_t)ti] = _target_digest64_csr(t_aa + ts, t_3di + ts, Lt);
            }
        });
        return dh;
    };
    if (mode == 0) {
        std::vector<std::atomic<int64_t>> cnt((size_t)n_keys);
        _parallax_parallel_chunks(n_keys, 16384, [&](auto&& _next) {
            int32_t _b0, _b1; while (_next(_b0, _b1))
            for (int32_t i = _b0; i < _b1; ++i) cnt[i].store(0, std::memory_order_relaxed);
        });
        _parallax_parallel_chunks(n_targets, 256, [&](auto&& _next) {
            int32_t _b0, _b1; while (_next(_b0, _b1))
            for (int32_t ti = _b0; ti < _b1; ++ti) {
                int64_t ts = t_offsets[ti]; int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
                const uint8_t* aa = t_aa + ts; const uint8_t* s3 = t_3di + ts;
                for (int32_t pos = 0; pos < Lt; pos += st) {
                    int32_t k = (tbl < 4)
                        ? _seed_key_aa(aa, aa2m11, pos, Lt, 1, tbl, w_m11, n_m11_keys)
                        : _seed_key_3di(aa, s3, pos, Lt, 1, tbl, w_3di, n_3di_keys);
                    if (k >= 0) {
                        if (l1_id != nullptr && m1 > 0 && l1_id[k] >= 0) {
                            int32_t e1, e2;
                            _ext_flank_syms(aa, s3, aa2m11, pos, Lt, 1, tbl, w_m11, w_3di, e1, e2);
                            k = _resolve_ext_key(k, e1, e2, n_base, alpha, l1_id, m1, l2_id, m2);
                        }
                        cnt[k].fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
        std::vector<uint32_t> thr_local;
        uint32_t* thr = thr_io;
        if (thr == nullptr) {
            thr_local.resize((size_t)n_keys, 0xFFFFFFFFu);
            thr = thr_local.data();
        }
        bool any_over = false;
        for (int32_t i = 0; i < n_keys; ++i) {
            if (l1_id != nullptr && m1 > 0) {
                if (i < n_base && l1_id[i] >= 0) { thr[i] = 0xFFFFFFFFu; continue; }
                if (l2_id != nullptr && m2 > 0 && i >= n_base && i < n_base + m1 * alpha && l2_id[i - n_base] >= 0) {
                    thr[i] = 0xFFFFFFFFu; continue;
                }
            }
            int64_t c = cnt[i].load(std::memory_order_relaxed);
            int64_t ce = (global_df != nullptr && global_df[i] > c) ? global_df[i] : c;
            uint32_t t = _inv_df_keep_u32_csr(ce, max_df);
            thr[i] = t;
            if (t != 0xFFFFFFFFu) any_over = true;
        }
        if (any_over) {
            auto dh = build_digests();
            for (int32_t i = 0; i < n_keys; ++i) {
                if (thr[i] != 0xFFFFFFFFu) cnt[i].store(0, std::memory_order_relaxed);
            }
            _parallax_parallel_chunks(n_targets, 256, [&](auto&& _next) {
                int32_t _b0, _b1; while (_next(_b0, _b1))
                for (int32_t ti = _b0; ti < _b1; ++ti) {
                    int64_t ts = t_offsets[ti]; int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
                    const uint8_t* aa = t_aa + ts; const uint8_t* s3 = t_3di + ts;
                    uint64_t sh = dh[(size_t)ti];
                    for (int32_t pos = 0; pos < Lt; pos += st) {
                        int32_t k = (tbl < 4)
                            ? _seed_key_aa(aa, aa2m11, pos, Lt, 1, tbl, w_m11, n_m11_keys)
                            : _seed_key_3di(aa, s3, pos, Lt, 1, tbl, w_3di, n_3di_keys);
                        if (k >= 0) {
                            if (l1_id != nullptr && m1 > 0 && l1_id[k] >= 0) {
                                int32_t e1, e2;
                                _ext_flank_syms(aa, s3, aa2m11, pos, Lt, 1, tbl, w_m11, w_3di, e1, e2);
                                k = _resolve_ext_key(k, e1, e2, n_base, alpha, l1_id, m1, l2_id, m2);
                            }
                            if (thr[k] != 0xFFFFFFFFu && _keep_over_df_occ_csr(sh, pos, k, thr[k])) {
                                cnt[k].fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                }
            });
        }
        int64_t acc = 0; indptr[0] = 0;
        for (int32_t i = 0; i < n_keys; ++i) {
            int64_t c = cnt[i].load(std::memory_order_relaxed);
            acc += c; indptr[i + 1] = acc;
        }
        return acc;
    } else {
        bool any_over = false;
        if (thr_io != nullptr) {
            for (int32_t i = 0; i < n_keys; ++i) {
                if (thr_io[i] != 0xFFFFFFFFu) { any_over = true; break; }
            }
        }
        std::vector<uint64_t> dh;
        if (any_over) dh = build_digests();
        std::vector<std::atomic<int64_t>> cur((size_t)n_keys);
        _parallax_parallel_chunks(n_keys, 16384, [&](auto&& _next) {
            int32_t _b0, _b1; while (_next(_b0, _b1))
            for (int32_t i = _b0; i < _b1; ++i) cur[i].store(indptr[i], std::memory_order_relaxed);
        });
        _parallax_parallel_chunks(n_targets, 256, [&](auto&& _next) {
            int32_t _b0, _b1; while (_next(_b0, _b1))
            for (int32_t ti = _b0; ti < _b1; ++ti) {
                int64_t ts = t_offsets[ti]; int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
                const uint8_t* aa = t_aa + ts; const uint8_t* s3 = t_3di + ts;
                uint64_t sh = any_over ? dh[(size_t)ti] : 0ULL;
                for (int32_t pos = 0; pos < Lt; pos += st) {
                    int32_t k = (tbl < 4)
                        ? _seed_key_aa(aa, aa2m11, pos, Lt, 1, tbl, w_m11, n_m11_keys)
                        : _seed_key_3di(aa, s3, pos, Lt, 1, tbl, w_3di, n_3di_keys);
                    if (k >= 0) {
                        if (l1_id != nullptr && m1 > 0 && l1_id[k] >= 0) {
                            int32_t e1, e2;
                            _ext_flank_syms(aa, s3, aa2m11, pos, Lt, 1, tbl, w_m11, w_3di, e1, e2);
                            k = _resolve_ext_key(k, e1, e2, n_base, alpha, l1_id, m1, l2_id, m2);
                        }
                        if (indptr[k + 1] > indptr[k]) {
                            if (any_over && thr_io[k] != 0xFFFFFFFFu && !_keep_over_df_occ_csr(sh, pos, k, thr_io[k])) {
                                continue;
                            }
                            int64_t idx = cur[k].fetch_add(1, std::memory_order_relaxed);
                            if (idx < indptr[k + 1]) {
                                pt[idx] = (uint32_t)ti; pp[idx] = (uint32_t)pos;
                            }
                        }
                    }
                }
            }
        });
        return indptr[n_keys];
    }
}

int64_t build_block_seed_csr_cpp(
    int32_t n_targets,
    const int64_t* t_offsets, const uint8_t* t_aa, const uint8_t* t_3di, const uint8_t* aa2m11,
    int32_t tbl, int32_t w_m11, int32_t n_m11_keys, int32_t w_3di, int32_t n_3di_keys,
    int32_t stride, int64_t max_df, int32_t mode,
    int64_t* indptr, uint32_t* pt, uint32_t* pp,
    const int64_t* global_df, uint32_t* thr_io
) {
    return build_block_seed_csr_ext_cpp(
        n_targets, t_offsets, t_aa, t_3di, aa2m11,
        tbl, w_m11, n_m11_keys, w_3di, n_3di_keys,
        stride, max_df, mode, indptr, pt, pp, global_df, thr_io,
        nullptr, 0, nullptr, 0
    );
}

static inline int32_t _encode_3di_arr_key_cpu(
    int32_t tbl, const uint8_t* st, int32_t w_3di, int32_t n_3di_keys
) {
    uint64_t key = 0;
    for (int32_t c = 0; c < w_3di; ++c) key = key * 20ULL + (uint64_t)st[c];
    if (w_3di == 5 && n_3di_keys == 3200000) return (int32_t)key;
    return (int32_t)_hash_seed_u64(key ^ ((uint64_t)tbl * 0x9e3779b97f4a7c15ULL), (uint32_t)n_3di_keys);
}

static inline float ungapped_diag_dual(
    const uint8_t* q_aa, const uint8_t* q_3d, const float* q_al, const float* q_bi,
    int32_t q_len, int32_t q_pos, int32_t q_step,
    const uint8_t* t_aa, const uint8_t* t_3d, const uint8_t* t_bi, int32_t t_len, int32_t t_pos,
    const float* b62, const float* m3di, const int8_t* q_prof_w = nullptr
) {
    float ble = 0.0f, sce = 0.0f, blj = 0.0f, scj = 0.0f;
    int32_t qi = q_pos, tj = t_pos;
    while (qi >= 0 && tj >= 0) {
        int qa = q_aa[qi], ta = t_aa[tj];
        float se, sj;
        if (qa >= 20 || ta >= 20) { se = -2.0f; sj = -2.0f; }
        else {
            se = b62[ta * 20 + qa];
            float al = q_al[qi];
            if (al > 0.0f) {
                float bv = (t_bi != nullptr) ? (0.5f * (q_bi[qi] + (float)t_bi[tj] * 0.02f)) : q_bi[qi];
                const int q3_v = (int)(q_3d[qi] & 0x1F), t3_v = (int)(t_3d[tj] & 0x1F);
                const float s3_m = (q3_v < 20 && t3_v < 20) ? ((q_prof_w != nullptr) ? (float(q_prof_w[(int64_t)qi * 20 + t3_v]) * 0.0625f) : m3di[q3_v * 20 + t3_v]) : 0.0f;
                sj = (1.0f - al) * se + al * (s3_m - bv);
            } else sj = se;
        }
        sce += se; scj += sj;
        if (sce > ble) ble = sce;
        if (scj > blj) blj = scj;
        if (sce < ble - 5.5f && scj < blj - 5.5f) break;
        qi -= q_step; tj -= 1;
    }
    float bre = 0.0f, brj = 0.0f;
    sce = 0.0f; scj = 0.0f;
    qi = q_pos + q_step; tj = t_pos + 1;
    while (qi < q_len && tj < t_len) {
        int qa = q_aa[qi], ta = t_aa[tj];
        float se, sj;
        if (qa >= 20 || ta >= 20) { se = -2.0f; sj = -2.0f; }
        else {
            se = b62[ta * 20 + qa];
            float al = q_al[qi];
            if (al > 0.0f) {
                float bv = (t_bi != nullptr) ? (0.5f * (q_bi[qi] + (float)t_bi[tj] * 0.02f)) : q_bi[qi];
                const int q3_v = (int)(q_3d[qi] & 0x1F), t3_v = (int)(t_3d[tj] & 0x1F);
                const float s3_m = (q3_v < 20 && t3_v < 20) ? ((q_prof_w != nullptr) ? (float(q_prof_w[(int64_t)qi * 20 + t3_v]) * 0.0625f) : m3di[q3_v * 20 + t3_v]) : 0.0f;
                sj = (1.0f - al) * se + al * (s3_m - bv);
            } else sj = se;
        }
        sce += se; scj += sj;
        if (sce > bre) bre = sce;
        if (scj > brj) brj = scj;
        if (sce < bre - 5.5f && scj < brj - 5.5f) break;
        qi += q_step; tj += 1;
    }
    float te = ble + bre, tj_s = blj + brj;
    return (te > tj_s) ? te : tj_s;
}

struct PrefSlot {
    int32_t tid;
    int32_t seen_stamp;
    int32_t b1_diag;
    float b1_sc;
    float b2_sc;
};

static inline uint32_t _hash_tid(int32_t tid) {
    uint32_t x = (uint32_t)tid;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    return (x >> 16) ^ x;
}

void prefilter_unified_prof_ext_cpp(
    int32_t W,
    const int32_t* win_q_idx, const int32_t* win_q_off, const int32_t* win_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat, const uint8_t* t_bias_flat,
    const float* b62, const float* m3di, const uint8_t* aa2m11,
    const int64_t* m6_ind, const uint32_t* m6_t, const uint32_t* m6_p,
    const int64_t* m6s_ind, const uint32_t* m6s_t, const uint32_t* m6s_p,
    const int64_t* m6a_ind, const uint32_t* m6a_t, const uint32_t* m6a_p,
    const int64_t* m6b_ind, const uint32_t* m6b_t, const uint32_t* m6b_p,
    const int64_t* d5_ind, const uint32_t* d5_t, const uint32_t* d5_p,
    const int64_t* d5s_ind, const uint32_t* d5s_t, const uint32_t* d5s_p,
    int32_t n_targets, int32_t top_k_out, int32_t max_df,
    float min_u_score, int32_t use_aa, int32_t use_3di,
    int32_t w_m11, int32_t n_m11_keys, int32_t w_3di, int32_t n_3di_keys, int32_t q_stride,
    int32_t* cand_t, float* cand_s,
    const int8_t* q_prof_flat, int32_t max_nb_drop, float min_nb_info, int32_t nb_only,
    const int32_t* const* ext_l1, const int32_t* ext_m1,
    const int32_t* const* ext_l2, const int32_t* ext_m2
) {
    if (W <= 0 || n_targets <= 0) return;

    const int64_t* tbl_ind[6] = {m6_ind, m6s_ind, m6a_ind, m6b_ind, d5_ind, d5s_ind};
    const uint32_t* tbl_t[6]  = {m6_t,   m6s_t,   m6a_t,   m6b_t,   d5_t,   d5s_t};
    const uint32_t* tbl_p[6]  = {m6_p,   m6s_p,   m6a_p,   m6b_p,   d5_p,   d5s_p};
    const int32_t* l1_arr[6]  = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    const int32_t* l2_arr[6]  = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int32_t m1_arr[6] = {0, 0, 0, 0, 0, 0};
    int32_t m2_arr[6] = {0, 0, 0, 0, 0, 0};
    if (ext_l1 != nullptr && ext_m1 != nullptr) {
        for (int t = 0; t < 6; ++t) {
            l1_arr[t] = ext_l1[t];
            m1_arr[t] = ext_m1[t];
            l2_arr[t] = (ext_l2 != nullptr) ? ext_l2[t] : nullptr;
            m2_arr[t] = (ext_m2 != nullptr) ? ext_m2[t] : 0;
        }
    }
    const int32_t qs_step = (q_stride == 1) ? 1 : 3;

    _parallax_parallel_chunks(W, 4, [&](auto&& _next) {
        uint32_t cap = 4096u;
        uint32_t mask = cap - 1u;
        std::vector<PrefSlot> tbl(cap);
        for (uint32_t i = 0; i < cap; ++i) tbl[i].seen_stamp = 0;
        std::vector<uint32_t> touched;
        touched.reserve(4096);
        int32_t stamp = 0;

        auto grow = [&]() {
            uint32_t new_cap = cap * 2u;
            uint32_t new_mask = new_cap - 1u;
            std::vector<PrefSlot> ntbl(new_cap);
            for (uint32_t i = 0; i < new_cap; ++i) ntbl[i].seen_stamp = 0;
            std::vector<uint32_t> ntouched;
            ntouched.reserve(touched.size() * 2);
            for (uint32_t idx : touched) {
                PrefSlot s = tbl[idx];
                uint32_t p = _hash_tid(s.tid) & new_mask;
                while (ntbl[p].seen_stamp == stamp) p = (p + 1u) & new_mask;
                ntbl[p] = s;
                ntouched.push_back(p);
            }
            tbl.swap(ntbl);
            touched.swap(ntouched);
            cap = new_cap;
            mask = new_mask;
        };

        auto record_pass0 = [&](int32_t tid, int32_t diag, float u) {
            if ((uint32_t)touched.size() * 5u >= cap * 3u) grow();
            uint32_t p = _hash_tid(tid) & mask;
            while (tbl[p].seen_stamp == stamp && tbl[p].tid != tid) p = (p + 1u) & mask;
            if (tbl[p].seen_stamp != stamp) {
                tbl[p].tid = tid;
                tbl[p].seen_stamp = stamp;
                tbl[p].b1_diag = diag;
                tbl[p].b1_sc = u;
                tbl[p].b2_sc = 0.0f;
                touched.push_back(p);
            } else if (u > tbl[p].b1_sc || (u == tbl[p].b1_sc && diag > tbl[p].b1_diag)) {
                tbl[p].b1_sc = u;
                tbl[p].b1_diag = diag;
            }
        };

        auto lookup_slot = [&](int32_t tid) -> PrefSlot* {
            uint32_t p = _hash_tid(tid) & mask;
            while (tbl[p].seen_stamp == stamp) {
                if (tbl[p].tid == tid) return &tbl[p];
                p = (p + 1u) & mask;
            }
            return nullptr;
        };

        std::vector<std::pair<float, int32_t>> top_buf;
        top_buf.reserve(4096);

        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t wi = _b0; wi < _b1; ++wi) {
            if (++stamp >= 2000000000) {
                for (uint32_t i = 0; i < cap; ++i) tbl[i].seen_stamp = 0;
                stamp = 1;
            }
            touched.clear();

            int32_t qi = win_q_idx[wi];
            int64_t qs = q_offsets[qi] + win_q_off[wi];
            int32_t q_len = win_q_len[wi];
            const uint8_t* q_aa_w = q_aa_flat + qs;
            const uint8_t* q_3d_w = q_3di_flat + qs;
            const float* q_al_w = q_alpha_flat + qs;
            const float* q_bi_w = q_bias_flat + qs;
            const int8_t* q_prof_w = (q_prof_flat != nullptr) ? (q_prof_flat + qs * 20) : nullptr;

            auto scan_posting = [&](int t_id, int32_t key, int32_t pos, int pass) {
                if (key < 0) return;
                if (l1_arr[t_id] != nullptr && m1_arr[t_id] > 0 && l1_arr[t_id][key] >= 0) {
                    int32_t e1, e2;
                    _ext_flank_syms(q_aa_w, q_3d_w, aa2m11, pos, q_len, qs_step, t_id, w_m11, w_3di, e1, e2);
                    const int32_t n_base_t = (t_id < 4) ? n_m11_keys : n_3di_keys;
                    const int32_t alpha_t = (t_id < 4) ? 12 : 21;
                    key = _resolve_ext_key(key, e1, e2, n_base_t, alpha_t, l1_arr[t_id], m1_arr[t_id], l2_arr[t_id], m2_arr[t_id]);
                }
                const int64_t* ind = tbl_ind[t_id];
                const uint32_t* pt_arr = tbl_t[t_id];
                const uint32_t* pp_arr = tbl_p[t_id];
                int64_t ls = ind[key], le = ind[key + 1];
                int64_t df = le - ls;
                (void)max_df;
                if (df <= 0) return;
                for (int64_t p_idx = ls; p_idx < le; ++p_idx) {
                    int32_t tid = (int32_t)pt_arr[p_idx];
                    int32_t tpos = (int32_t)pp_arr[p_idx];
                    int32_t diag = (qs_step == 1) ? (pos - tpos) : (pos - 3 * tpos);
                    if (pass == 0) {
                        int64_t ts = t_offsets[tid], te = t_offsets[tid + 1];
                        const uint8_t* tb_ptr = (t_bias_flat != nullptr) ? (t_bias_flat + ts) : nullptr;
                        float u = ungapped_diag_dual(
                            q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, qs_step,
                            t_aa_flat + ts, t_3di_flat + ts, tb_ptr, (int32_t)(te - ts), tpos, b62, m3di, q_prof_w
                        );
                        if (u >= 2.0f) record_pass0(tid, diag, u);
                    } else {
                        PrefSlot* sl = lookup_slot(tid);
                        if (sl == nullptr || sl->b1_sc < 2.8f) continue;
                        int32_t dd = std::abs(diag - sl->b1_diag);
                        if (qs_step == 1) {
                            if (dd <= 3 || dd > 60) continue;
                        } else {
                            if (dd == 0 || ((dd % 3) == 0 && dd <= 9) || dd > 180) continue;
                        }
                        int64_t ts = t_offsets[tid], te = t_offsets[tid + 1];
                        const uint8_t* tb_ptr = (t_bias_flat != nullptr) ? (t_bias_flat + ts) : nullptr;
                        float u = ungapped_diag_dual(
                            q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, qs_step,
                            t_aa_flat + ts, t_3di_flat + ts, tb_ptr, (int32_t)(te - ts), tpos, b62, m3di, q_prof_w
                        );
                        if (u >= 2.0f && u > sl->b2_sc) sl->b2_sc = u;
                    }
                }
            };

            const int n_passes = nb_only ? 1 : 2;
            for (int pass = 0; pass < n_passes; ++pass) {
                for (int t_id = 0; t_id < 6; ++t_id) {
                    if (nb_only && t_id < 4) continue;
                    if (t_id < 4 && !use_aa) continue;
                    if (t_id >= 4 && !use_3di) continue;
                    for (int32_t pos = 0; pos < q_len; ++pos) {
                        int32_t key0 = (t_id < 4)
                            ? _seed_key_aa(q_aa_w, aa2m11, pos, q_len, qs_step, t_id, w_m11, n_m11_keys)
                            : _seed_key_3di(q_aa_w, q_3d_w, pos, q_len, qs_step, t_id, w_3di, n_3di_keys);
                        if (!nb_only) scan_posting(t_id, key0, pos, pass);
                        if (pass == 0 && t_id >= 4 && key0 >= 0 && q_prof_w != nullptr && max_nb_drop > 0 && w_3di <= 6) {
                            static const int8_t OFF3[2][6] = {{0,1,2,3,4,5},{0,1,3,4,5,6}};
                            const int t3 = t_id - 4;
                            uint8_t b0[6], b1[6], b2[6];
                            int16_t d1[6], d2[6];
                            float modal_info = 0.0f;
                            for (int c = 0; c < w_3di; ++c) {
                                const int32_t p_c = pos + (int32_t)OFF3[t3][c] * qs_step;
                                const int8_t* pr = q_prof_w + (int64_t)p_c * 20;
                                int s_top0 = -999, s_top1 = -999, s_top2 = -999;
                                uint8_t a_top0 = 0, a_top1 = 0, a_top2 = 0;
                                for (uint8_t a = 0; a < 20; ++a) {
                                    int sv = (int)pr[a];
                                    if (sv > s_top0) { s_top2 = s_top1; a_top2 = a_top1; s_top1 = s_top0; a_top1 = a_top0; s_top0 = sv; a_top0 = a; }
                                    else if (sv > s_top1) { s_top2 = s_top1; a_top2 = a_top1; s_top1 = sv; a_top1 = a; }
                                    else if (sv > s_top2) { s_top2 = sv; a_top2 = a; }
                                }
                                b0[c] = a_top0; b1[c] = a_top1; b2[c] = a_top2;
                                d1[c] = (int16_t)(s_top0 - s_top1);
                                d2[c] = (int16_t)(s_top0 - s_top2);
                                modal_info += float(s_top0) * 0.0625f - q_bi_w[p_c];
                            }
                            int32_t key_mod = _encode_3di_arr_key_cpu(t_id, b0, w_3di, n_3di_keys);
                            if (key_mod != key0 && modal_info >= min_nb_info) scan_posting(t_id, key_mod, pos, 0);

                            constexpr int K_NB_CAP = 15;
                            int32_t best_k[K_NB_CAP];
                            int16_t best_d[K_NB_CAP];
                            int n_nb = 0;
                            const int max_eff_drop = std::min((int)max_nb_drop, (int)std::floor((modal_info - min_nb_info) * 16.0f));
                            if (max_eff_drop < 0) continue;
                            auto try_push_nb = [&](int32_t cand_k, int16_t drop) {
                                if (cand_k == key0 || cand_k == key_mod || drop > max_eff_drop) return;
                                if (n_nb < K_NB_CAP) {
                                    best_k[n_nb] = cand_k; best_d[n_nb] = drop; ++n_nb;
                                } else {
                                    int worst_i = 0;
                                    for (int u = 1; u < K_NB_CAP; ++u) if (best_d[u] > best_d[worst_i]) worst_i = u;
                                    if (drop < best_d[worst_i]) { best_k[worst_i] = cand_k; best_d[worst_i] = drop; }
                                }
                            };
                            uint8_t cur_s[6];
                            for (int c = 0; c < w_3di; ++c) cur_s[c] = b0[c];
                            for (int c1 = 0; c1 < w_3di; ++c1) {
                                for (int r1 = 1; r1 <= 2; ++r1) {
                                    int16_t dr1 = (r1 == 1) ? d1[c1] : d2[c1];
                                    if (dr1 > max_eff_drop) continue;
                                    cur_s[c1] = (r1 == 1) ? b1[c1] : b2[c1];
                                    try_push_nb(_encode_3di_arr_key_cpu(t_id, cur_s, w_3di, n_3di_keys), dr1);
                                    for (int c2 = c1 + 1; c2 < w_3di; ++c2) {
                                        for (int r2 = 1; r2 <= 2; ++r2) {
                                            int16_t dr12 = dr1 + ((r2 == 1) ? d1[c2] : d2[c2]);
                                            if (dr12 > max_eff_drop) continue;
                                            cur_s[c2] = (r2 == 1) ? b1[c2] : b2[c2];
                                            try_push_nb(_encode_3di_arr_key_cpu(t_id, cur_s, w_3di, n_3di_keys), dr12);
                                        }
                                        cur_s[c2] = b0[c2];
                                    }
                                }
                                cur_s[c1] = b0[c1];
                            }
                            for (int u = 0; u < n_nb; ++u) scan_posting(t_id, best_k[u], pos, 0);
                        }
                    }
                }
            }

            top_buf.clear();
            for (uint32_t idx : touched) {
                const PrefSlot& s = tbl[idx];
                float b2 = s.b2_sc;
                float sc = s.b1_sc + 0.65f * (b2 * b2) / (b2 + 2.8f);
                if (sc >= min_u_score) top_buf.emplace_back(sc, s.tid);
            }

            int32_t n_valid = (int32_t)top_buf.size();
            int32_t k_out = (n_valid < top_k_out) ? n_valid : top_k_out;
            auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            };
            if (k_out > 0) {
                if (n_valid > k_out) {
                    std::nth_element(top_buf.begin(), top_buf.begin() + k_out, top_buf.end(), cmp);
                }
                std::sort(top_buf.begin(), top_buf.begin() + k_out, cmp);
            }
            int32_t* out_t = cand_t + (int64_t)wi * top_k_out;
            float* out_s = cand_s + (int64_t)wi * top_k_out;
            for (int32_t k = 0; k < k_out; ++k) {
                out_t[k] = top_buf[k].second;
                out_s[k] = top_buf[k].first;
            }
            for (int32_t k = k_out; k < top_k_out; ++k) {
                out_t[k] = -1;
                out_s[k] = 0.0f;
            }
        }
    });
}

void prefilter_unified_prof_cpp(
    int32_t W,
    const int32_t* win_q_idx, const int32_t* win_q_off, const int32_t* win_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat, const uint8_t* t_bias_flat,
    const float* b62, const float* m3di, const uint8_t* aa2m11,
    const int64_t* m6_ind, const uint32_t* m6_t, const uint32_t* m6_p,
    const int64_t* m6s_ind, const uint32_t* m6s_t, const uint32_t* m6s_p,
    const int64_t* m6a_ind, const uint32_t* m6a_t, const uint32_t* m6a_p,
    const int64_t* m6b_ind, const uint32_t* m6b_t, const uint32_t* m6b_p,
    const int64_t* d5_ind, const uint32_t* d5_t, const uint32_t* d5_p,
    const int64_t* d5s_ind, const uint32_t* d5s_t, const uint32_t* d5s_p,
    int32_t n_targets, int32_t top_k_out, int32_t max_df,
    float min_u_score, int32_t use_aa, int32_t use_3di,
    int32_t w_m11, int32_t n_m11_keys, int32_t w_3di, int32_t n_3di_keys, int32_t q_stride,
    int32_t* cand_t, float* cand_s,
    const int8_t* q_prof_flat, int32_t max_nb_drop, float min_nb_info, int32_t nb_only
) {
    prefilter_unified_prof_ext_cpp(
        W, win_q_idx, win_q_off, win_q_len, q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa2m11,
        m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, m6a_ind, m6a_t, m6a_p,
        m6b_ind, m6b_t, m6b_p, d5_ind, d5_t, d5_p, d5s_ind, d5s_t, d5s_p,
        n_targets, top_k_out, max_df, min_u_score, use_aa, use_3di,
        w_m11, n_m11_keys, w_3di, n_3di_keys, q_stride, cand_t, cand_s,
        q_prof_flat, max_nb_drop, min_nb_info, nb_only,
        nullptr, nullptr, nullptr, nullptr
    );
}

void prefilter_unified_cpp(
    int32_t W,
    const int32_t* win_q_idx, const int32_t* win_q_off, const int32_t* win_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat, const uint8_t* t_bias_flat,
    const float* b62, const float* m3di, const uint8_t* aa2m11,
    const int64_t* m6_ind, const uint32_t* m6_t, const uint32_t* m6_p,
    const int64_t* m6s_ind, const uint32_t* m6s_t, const uint32_t* m6s_p,
    const int64_t* m6a_ind, const uint32_t* m6a_t, const uint32_t* m6a_p,
    const int64_t* m6b_ind, const uint32_t* m6b_t, const uint32_t* m6b_p,
    const int64_t* d5_ind, const uint32_t* d5_t, const uint32_t* d5_p,
    const int64_t* d5s_ind, const uint32_t* d5s_t, const uint32_t* d5s_p,
    int32_t n_targets, int32_t top_k_out, int32_t max_df,
    float min_u_score, int32_t use_aa, int32_t use_3di,
    int32_t w_m11, int32_t n_m11_keys, int32_t w_3di, int32_t n_3di_keys, int32_t q_stride,
    int32_t* cand_t, float* cand_s
) {
    prefilter_unified_prof_cpp(
        W, win_q_idx, win_q_off, win_q_len, q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa2m11,
        m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, m6a_ind, m6a_t, m6a_p, m6b_ind, m6b_t, m6b_p,
        d5_ind, d5_t, d5_p, d5s_ind, d5s_t, d5s_p,
        n_targets, top_k_out, max_df, min_u_score, use_aa, use_3di,
        w_m11, n_m11_keys, w_3di, n_3di_keys, q_stride, cand_t, cand_s, nullptr, 0, 0.0f, 0
    );
}

// =============================================================================
// 3. UNIFIED 2-LEVEL GRIEWANK O(L_t) LINEAR-SPACE EXACT 3-STATE GOTOH TRACEBACK
//    Bit-for-bit identical IEEE-754 float32 recurrence and tie-breaking to full
//    O(Lq * Lt) table across all lengths, while bounding memory on 36,000-AA Titin
//    (108,000 nt x 36,000 AA = 3.89B cells) from 3.89 GB down to ~140 MB.
// =============================================================================
struct _TokV2TbCtx {
    const int8_t* q_z_i8;          // (L_q, 64) int8
    const uint8_t* q_phi_u8;       // (L_q,) uint8
    const uint8_t* q_tok_bias_u8;  // (L_q,) uint8 (0.05 nat/step)
    const uint8_t* t_p3_vq;        // (L_t,) uint8
    const uint32_t* t_tok_pq4;     // (L_t,) uint32
    const uint8_t* t_tok_bias_u8;  // (L_t,) uint8 (0.05 nat/step)
    const int8_t* cb_i8;           // (4, 256, 16) int8
    const float* c256_f32;         // (256, 20) float32 (float16-rounded)
    const float* exp_prof_lut;     // (256,) float32: exp(int8 * 0.0625f)
    const float* phi_t_lut8;       // (8,) float32
    float w_tok;
    float kappa_over_denom;
    float psi_tok;
    int64_t ts;
    const int8_t* q_dm_i8;
    const int8_t* q_dp_i8;
};

static inline void _precompute_target_sym_evo_cols(
    int32_t Lt, int64_t ts, bool reverse_target,
    const uint8_t* t_aa_flat, const uint8_t* t_3di_flat, const uint16_t* t_rvq_flat,
    const float* rvq_cb_T,
    std::vector<float>& dm_t_20, std::vector<int8_t>& dm_t_i8
) {
    dm_t_20.resize((size_t)Lt * 20);
    dm_t_i8.resize((size_t)Lt * 20);
    for (int32_t jm1 = 0; jm1 < Lt; ++jm1) {
        const int64_t tp = reverse_target ? (ts + Lt - 1 - jm1) : (ts + jm1);
        const uint8_t ta = t_aa_flat[tp];
        float* dmf = dm_t_20.data() + (size_t)jm1 * 20;
        int8_t* dmi = dm_t_i8.data() + (size_t)jm1 * 20;
        if (ta < 20) {
            const uint16_t rc = t_rvq_flat[tp];
            const float rg = g_cpu_rvq_conf[(t_3di_flat[tp] >> 5) & 7];
            const int r0 = rc & 15, r1 = 16 + ((rc >> 4) & 15), r2 = 32 + ((rc >> 8) & 15), r3 = 48 + ((rc >> 12) & 15);
            for (int x = 0; x < 20; ++x) {
                const float* rx = rvq_cb_T + x * 64;
                const float dmx = rg * (rx[r0] + rx[r1] + rx[r2] + rx[r3]);
                dmf[x] = dmx;
                dmi[x] = (int8_t)(int)std::nearbyintf(std::min(127.0f, std::max(-127.0f, dmx * 32.0f)));
            }
        } else {
            for (int x = 0; x < 20; ++x) { dmf[x] = 0.0f; dmi[x] = 0; }
        }
    }
}

static inline float _eval_sym_evo_precomp(
    float b62_val, float dm_qa_raw, int ta,
    const int8_t* qdm_row, const int8_t* qdp_row, const int8_t* dmt_i8_col
) {
    int32_t cov_i32 = 0;
    for (int x = 0; x < 20; ++x) {
        cov_i32 += (int32_t)qdp_row[x] * (int32_t)dmt_i8_col[x];
    }
    return ((b62_val + dm_qa_raw) + (float)qdm_row[ta] * 0.03125f) + (float)cov_i32 * (1.0f / 4064.0f);
}

static inline void _tok_v2_prepare_row(
    const _TokV2TbCtx* tc,
    int64_t qp,
    const int8_t* pr,
    float row_p3[256],
    int32_t row_dot[1024],
    float& qphi_out,
    int& qtb_out
) {
    if (pr != nullptr) {
        float qe[20];
        for (int a = 0; a < 20; ++a) qe[a] = tc->exp_prof_lut[(uint8_t)pr[a]];
        for (int v = 0; v < 256; ++v) {
            const float* cr = tc->c256_f32 + v * 20;
            float acc = 0.0f;
            for (int a = 0; a < 20; ++a) acc += qe[a] * cr[a];
            row_p3[v] = std::log(std::max(1e-6f, acc));
        }
    } else {
        for (int v = 0; v < 256; ++v) row_p3[v] = 0.0f;
    }
    const uint8_t p_u8 = tc->q_phi_u8[qp];
    qphi_out = (float)p_u8 * (1.0f / 255.0f);
    qtb_out = (int)tc->q_tok_bias_u8[qp];
    if (p_u8 > 0) {
        const int8_t* qz = tc->q_z_i8 + qp * 64;
        for (int m = 0; m < 4; ++m) {
            const int8_t* qm = qz + m * 16;
            const int8_t* cbm = tc->cb_i8 + m * 256 * 16;
            int32_t* dst = row_dot + m * 256;
            for (int c = 0; c < 256; ++c) {
                const int8_t* cc = cbm + c * 16;
                int32_t acc = 0;
                for (int d = 0; d < 16; ++d) acc += (int32_t)qm[d] * (int32_t)cc[d];
                dst[c] = acc;
            }
        }
    }
}

extern "C++" {
template <bool HAS_MASK>
static inline void _fsw3_tb_forward_range_impl(
    int32_t i_begin, int32_t i_end, int32_t Lt, size_t stride, int32_t qs_step,
    int64_t qs,
    const uint8_t* q_aa, const uint8_t* q_3d, const float* q_al, const float* q_bi,
    const uint8_t* t_aa, const uint8_t* t_3d, const uint16_t* t_rvq, const uint8_t* t_bi,
    bool has_tb,
    const float* rvq_cb_T, const float* b62_T, const float* m3di,
    float go, float ge, float fs, float stop_pen,
    const int8_t* q_3di_prof_flat,
    float* ring_state,        // [16 * stride]: H_ring = [0..8*stride), I_ring = [8*stride..16*stride)
    uint8_t* bt_out,          // nullptr or [(i_end - i_begin) * stride]
    int32_t ckpt_stride,      // 0 if not saving checkpoints, else multiple of 8
    float* ckpt_buf,          // nullptr or checkpoint destination (saves ring_state BEFORE row i when (i - i_begin) % ckpt_stride == 0)
    float* best_io, int32_t* bi_io, int32_t* bj_io,
    const _TokV2TbCtx* tok_ctx = nullptr,
    int32_t n_masks = 0,
    const int32_t* mq0 = nullptr, const int32_t* mq1 = nullptr,
    const int32_t* mt0 = nullptr, const int32_t* mt1 = nullptr
) {
    float* H_ring = ring_state;
    float* I_ring = ring_state + 8 * stride;
    const size_t ring_floats = 16 * stride;
    float best = best_io ? *best_io : 0.0f;
    int32_t bi = bi_io ? *bi_io : 0;
    int32_t bj = bj_io ? *bj_io : 0;
    const bool has_tok_v2 = (tok_ctx != nullptr && tok_ctx->t_p3_vq != nullptr && tok_ctx->q_z_i8 != nullptr);
    int32_t row_mt0[32], row_mt1[32];

    for (int32_t i = i_begin; i < i_end; ++i) {
        int32_t n_row_m = 0;
        if constexpr (HAS_MASK) {
            for (int32_t mm = 0; mm < n_masks; ++mm) {
                if (i >= mq0[mm] && i <= mq1[mm]) {
                    if (n_row_m < 32) {
                        row_mt0[n_row_m] = mt0[mm];
                        row_mt1[n_row_m] = mt1[mm];
                    }
                    ++n_row_m;
                }
            }
        }
        auto _cell_masked = [&](int32_t jm1_c) -> bool {
            if constexpr (!HAS_MASK) {
                (void)jm1_c;
                return false;
            } else {
                if (n_row_m == 0) return false;
                if (n_row_m <= 32) {
                    for (int32_t rm = 0; rm < n_row_m; ++rm) {
                        if (jm1_c >= row_mt0[rm] && jm1_c <= row_mt1[rm]) return true;
                    }
                    return false;
                }
                for (int32_t mm = 0; mm < n_masks; ++mm) {
                    if (i >= mq0[mm] && i <= mq1[mm] && jm1_c >= mt0[mm] && jm1_c <= mt1[mm]) return true;
                }
                return false;
            }
        };
        if (ckpt_stride > 0 && ckpt_buf != nullptr && ((i - i_begin) % ckpt_stride) == 0) {
            size_t slot = (size_t)((i - i_begin) / ckpt_stride);
            std::memcpy(ckpt_buf + slot * ring_floats, ring_state, ring_floats * sizeof(float));
        }
        int cur = i & 7, im2 = (i - 2) & 7, im3 = (i - qs_step) & 7, im4 = (i - 4) & 7;
        float* H_cur = H_ring + cur * stride;
        float* I_cur = I_ring + cur * stride;
        const float* H_m2 = H_ring + im2 * stride;
        const float* H_m3 = H_ring + im3 * stride;
        const float* H_m4 = H_ring + im4 * stride;
        const float* I_m3 = I_ring + im3 * stride;
        uint8_t* bt_row = (bt_out != nullptr) ? (bt_out + (size_t)(i - i_begin) * stride) : nullptr;

        H_cur[0] = 0.0f; I_cur[0] = -1e9f;
        if (bt_row != nullptr) bt_row[0] = 0;
        float E_prev = -1e9f;
        float H_prev = 0.0f;

        int aa = q_aa[i];
        float al = q_al[i], qbi = q_bi[i];
        const float* rr = (aa < 20) ? (rvq_cb_T + aa * 64) : nullptr;
        const float* br = (aa < 20) ? (b62_T + aa * 20) : nullptr;
        const int q3_i = (int)(q_3d[i] & 0x1F);
        const float* mr = (al > 0.0f && q3_i < 20) ? (m3di + q3_i * 20) : nullptr;
        const int8_t* pr = (al > 0.0f && q_3di_prof_flat != nullptr) ? (q_3di_prof_flat + (qs + i) * 20) : nullptr;
        const bool has_m2 = (qs_step == 3 && i >= 2), has_m3 = (i >= qs_step), has_m4 = (qs_step == 3 && i >= 4);

        if (aa < 20 && !(al > 0.0f)) {
            const int8_t* qdm_r0 = (tok_ctx != nullptr && tok_ctx->q_dm_i8 != nullptr && tok_ctx->q_dp_i8 != nullptr) ? (tok_ctx->q_dm_i8 + (qs + i) * 20) : nullptr;
            const int8_t* qdp_r0 = (qdm_r0 != nullptr) ? (tok_ctx->q_dp_i8 + (qs + i) * 20) : nullptr;
            for (int32_t j = 1; j <= Lt; ++j) {
                int32_t jm1 = j - 1;
                int ta = t_aa[jm1];
                float s_ij;
                if (ta == 20) { s_ij = stop_pen; }
                else if (ta >= 20) { s_ij = -0.25f; }
                else {
                    uint16_t rc = t_rvq[jm1];
                    float rg = g_cpu_rvq_conf[(t_3d[jm1] >> 5) & 7];
                    const int r0 = rc & 15, r1 = 16 + ((rc >> 4) & 15), r2 = 32 + ((rc >> 8) & 15), r3 = 48 + ((rc >> 12) & 15);
                    const float dm_qa = rg * (rr[r0] + rr[r1] + rr[r2] + rr[r3]);
                    if (qdm_r0 != nullptr) {
                        int32_t cov_i32 = 0;
                        for (int x = 0; x < 20; ++x) {
                            const float* rx = rvq_cb_T + x * 64;
                            const float dmx = rg * (rx[r0] + rx[r1] + rx[r2] + rx[r3]);
                            cov_i32 += (int32_t)qdp_r0[x] * (int32_t)(int)std::nearbyintf(std::min(127.0f, std::max(-127.0f, dmx * 32.0f)));
                        }
                        s_ij = ((br[ta] + dm_qa) + (float)qdm_r0[ta] * 0.03125f) + (float)cov_i32 * (1.0f / 4064.0f);
                    } else {
                        s_ij = br[ta] + dm_qa;
                    }
                }
                float prev_m = 0.0f; uint8_t m_src = 1;
                if (has_m3) { float v = H_m3[jm1]; if (v > prev_m) { prev_m = v; m_src = 1; } }
                if (has_m2) { float v = H_m2[jm1] - fs; if (v > prev_m) { prev_m = v; m_src = 2; } }
                if (has_m4) { float v = H_m4[jm1] - fs; if (v > prev_m) { prev_m = v; m_src = 3; } }
                float m_val = prev_m + s_ij;

                float eo = H_prev - go, ee = E_prev - ge;
                uint8_t e_ext_bit = (ee > eo) ? 0x08 : 0x00;
                float e_val = (ee > eo) ? ee : eo;
                E_prev = e_val;

                float i_val = -1e9f; uint8_t i_ext_bit = 0x00;
                if (has_m3) {
                    float io = H_m3[j] - go, ie = I_m3[j] - ge;
                    if (ie > io) { i_val = ie; i_ext_bit = 0x10; } else i_val = io;
                }
                I_cur[j] = i_val;

                float h_val = 0.0f; uint8_t code = 0;
                if (m_val > h_val) { h_val = m_val; code = m_src; }
                if (e_val > h_val) { h_val = e_val; code = 4; }
                if (i_val > h_val) { h_val = i_val; code = 5; }
                if constexpr (HAS_MASK) {
                    if (_cell_masked(jm1)) {
                        h_val = 0.0f; code = 0;
                        E_prev = -1e9f; I_cur[j] = -1e9f;
                    }
                }
                H_cur[j] = h_val; H_prev = h_val;
                if (bt_row != nullptr) bt_row[j] = code | e_ext_bit | i_ext_bit;
                if (best_io != nullptr && h_val > best) { best = h_val; bi = i; bj = j; }
            }
        } else {
            float row_p3[256];
            int32_t row_dot[1024];
            float qphi_f = 0.0f;
            int qtb_i = 0;
            if (has_tok_v2 && aa < 20 && al > 0.0f) {
                _tok_v2_prepare_row(tok_ctx, qs + i, pr, row_p3, row_dot, qphi_f, qtb_i);
            }
            const int8_t* qdm_r = (tok_ctx != nullptr && tok_ctx->q_dm_i8 != nullptr && tok_ctx->q_dp_i8 != nullptr && aa < 20) ? (tok_ctx->q_dm_i8 + (qs + i) * 20) : nullptr;
            const int8_t* qdp_r = (qdm_r != nullptr) ? (tok_ctx->q_dp_i8 + (qs + i) * 20) : nullptr;
            for (int32_t j = 1; j <= Lt; ++j) {
                int32_t jm1 = j - 1;
                float s_ij;
                int ta = t_aa[jm1];
                if (aa == 20 || ta == 20) s_ij = stop_pen;
                else if (aa >= 20 || ta >= 20) s_ij = -0.25f;
                else {
                    uint16_t rc = t_rvq[jm1];
                    uint8_t t3_raw = t_3d[jm1];
                    float rg = g_cpu_rvq_conf[(t3_raw >> 5) & 7];
                    const int r0 = rc & 15, r1 = 16 + ((rc >> 4) & 15), r2 = 32 + ((rc >> 8) & 15), r3 = 48 + ((rc >> 12) & 15);
                    const float dm_qa = rg * (rr[r0] + rr[r1] + rr[r2] + rr[r3]);
                    float s_evo;
                    if (qdm_r != nullptr) {
                        int32_t cov_i32 = 0;
                        for (int x = 0; x < 20; ++x) {
                            const float* rx = rvq_cb_T + x * 64;
                            const float dmx = rg * (rx[r0] + rx[r1] + rx[r2] + rx[r3]);
                            cov_i32 += (int32_t)qdp_r[x] * (int32_t)(int)std::nearbyintf(std::min(127.0f, std::max(-127.0f, dmx * 32.0f)));
                        }
                        s_evo = ((br[ta] + dm_qa) + (float)qdm_r[ta] * 0.03125f) + (float)cov_i32 * (1.0f / 4064.0f);
                    } else {
                        s_evo = br[ta] + dm_qa;
                    }
                    const uint8_t c_code = (t3_raw >> 5) & 7;
                    float al_eff = std::min(1.0f, al * TCONF_SQRT_LUT[c_code]);
                    float b_val = has_tb ? (0.5f * (qbi + (float)t_bi[jm1] * 0.02f)) : qbi;
                    if (has_tok_v2 && al > 0.0f) {
                        const int64_t tp_g = tok_ctx->ts + jm1;
                        const float s3_net = row_p3[tok_ctx->t_p3_vq[tp_g]] - b_val;
                        const float w_eff = tok_ctx->w_tok * qphi_f * tok_ctx->phi_t_lut8[c_code];
                        float s_str = s3_net;
                        if (w_eff > 0.0f) {
                            const uint32_t pk = tok_ctx->t_tok_pq4[tp_g];
                            const int32_t d_i32 = row_dot[pk & 255u] + row_dot[256 + ((pk >> 8) & 255u)]
                                                + row_dot[512 + ((pk >> 16) & 255u)] + row_dot[768 + ((pk >> 24) & 255u)];
                            const float ell = (float)d_i32 * tok_ctx->kappa_over_denom - tok_ctx->psi_tok;
                            const float b_tok = 0.025f * (float)(qtb_i + (int)tok_ctx->t_tok_bias_u8[tp_g]);
                            s_str = (1.0f - w_eff) * s3_net + w_eff * (ell - b_tok);
                        }
                        s_ij = (1.0f - al_eff) * s_evo + al_eff * s_str;
                    } else {
                        int t3d = (int)(t3_raw & 0x1F);
                        float s3_v = (t3d < 20) ? ((pr != nullptr) ? ((float)pr[t3d] * 0.0625f) : ((mr != nullptr) ? mr[t3d] : 0.0f)) : 0.0f;
                        s_ij = (1.0f - al_eff) * s_evo + al_eff * (s3_v - b_val);
                    }
                }

                float prev_m = 0.0f; uint8_t m_src = 1;
                if (has_m3) { float v = H_m3[jm1]; if (v > prev_m) { prev_m = v; m_src = 1; } }
                if (has_m2) { float v = H_m2[jm1] - fs; if (v > prev_m) { prev_m = v; m_src = 2; } }
                if (has_m4) { float v = H_m4[jm1] - fs; if (v > prev_m) { prev_m = v; m_src = 3; } }
                float m_val = prev_m + s_ij;

                float eo = H_prev - go, ee = E_prev - ge;
                uint8_t e_ext_bit = (ee > eo) ? 0x08 : 0x00;
                float e_val = (ee > eo) ? ee : eo;
                E_prev = e_val;

                float i_val = -1e9f; uint8_t i_ext_bit = 0x00;
                if (has_m3) {
                    float io = H_m3[j] - go, ie = I_m3[j] - ge;
                    if (ie > io) { i_val = ie; i_ext_bit = 0x10; } else i_val = io;
                }
                I_cur[j] = i_val;

                float h_val = 0.0f; uint8_t code = 0;
                if (m_val > h_val) { h_val = m_val; code = m_src; }
                if (e_val > h_val) { h_val = e_val; code = 4; }
                if (i_val > h_val) { h_val = i_val; code = 5; }
                if constexpr (HAS_MASK) {
                    if (_cell_masked(jm1)) {
                        h_val = 0.0f; code = 0;
                        E_prev = -1e9f; I_cur[j] = -1e9f;
                    }
                }
                H_cur[j] = h_val; H_prev = h_val;
                if (bt_row != nullptr) bt_row[j] = code | e_ext_bit | i_ext_bit;
                if (best_io != nullptr && h_val > best) { best = h_val; bi = i; bj = j; }
            }
        }
    }
    if (best_io != nullptr) { *best_io = best; *bi_io = bi; *bj_io = bj; }
}
} // extern "C++"

static inline void _fsw3_tb_forward_range(
    int32_t i_begin, int32_t i_end, int32_t Lt, size_t stride, int32_t qs_step,
    int64_t qs,
    const uint8_t* q_aa, const uint8_t* q_3d, const float* q_al, const float* q_bi,
    const uint8_t* t_aa, const uint8_t* t_3d, const uint16_t* t_rvq, const uint8_t* t_bi,
    bool has_tb,
    const float* rvq_cb_T, const float* b62_T, const float* m3di,
    float go, float ge, float fs, float stop_pen,
    const int8_t* q_3di_prof_flat,
    float* ring_state,
    uint8_t* bt_out,
    int32_t ckpt_stride,
    float* ckpt_buf,
    float* best_io, int32_t* bi_io, int32_t* bj_io,
    const _TokV2TbCtx* tok_ctx = nullptr
) {
    _fsw3_tb_forward_range_impl<false>(
        i_begin, i_end, Lt, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi,
        t_aa, t_3d, t_rvq, t_bi, has_tb, rvq_cb_T, b62_T, m3di,
        go, ge, fs, stop_pen, q_3di_prof_flat, ring_state, bt_out,
        ckpt_stride, ckpt_buf, best_io, bi_io, bj_io, tok_ctx
    );
}

struct _HspUStatStep { uint8_t qa; uint8_t ta; float dv; };

static inline float _compute_hsp_ustat_mgf(
    const std::vector<_HspUStatStep>& hsp_steps,
    const float* b62_T
) {
    if (hsp_steps.empty()) return 1.0f;
    static constexpr double AA_BG[20] = {
        0.082557790212029011, 0.013809667007465849, 0.05463824808962154,  0.067247070559990796,
        0.038627039749064597, 0.070749521453165043, 0.02271590201942968,  0.059141397641435445,
        0.058040626509228609, 0.096567601235306638, 0.024116881259112287, 0.040628440791634211,
        0.047433205081428974, 0.039327528437583324, 0.055338736778140267, 0.066546581871472069,
        0.053637545705691576, 0.068648055387608861, 0.011007705734132898, 0.029220454476458359,
    };
    static constexpr double ALPHA = 17.969161926927114;
    static constexpr double GAMMA = 0.94586928298854656;
    static constexpr double LAM_REF = 0.91548740845250054;
    const size_t M = hsp_steps.size();
    std::vector<double> fwd(M), nf(M), wv(M, 0.0);
    double sf = 0.0, snf = 0.0;
    for (size_t i = 0; i < M; ++i) {
        const double d = (double)hsp_steps[M - 1 - i].dv;
        sf = GAMMA * sf + d; snf = GAMMA * snf + 1.0;
        fwd[i] = sf; nf[i] = snf;
    }
    double cq[20] = {}, ct[20] = {}, sw = 0.0, sw2 = 0.0;
    double sb = 0.0, snb = 0.0;
    for (size_t i = M; i-- > 0;) {
        const auto& stp = hsp_steps[M - 1 - i];
        const double d = (double)stp.dv;
        sb = GAMMA * sb + d; snb = GAMMA * snb + 1.0;
        const double sl = (fwd[i] + sb - d) / std::max(1.0, nf[i] + snb - 1.0);
        const double w = (sl > 0.0) ? (sl * sl) : 0.0;
        if (w > 0.0 && stp.qa < 20 && stp.ta < 20) {
            wv[i] = w; cq[stp.qa] += w; ct[stp.ta] += w;
            sw += w; sw2 += w * w;
        }
    }
    const double den_off = sw * sw - sw2;
    if (!(sw > 0.0 && sw2 > 0.0 && den_off > 1e-12)) return 1.0f;
    const double n_eff = (sw * sw) / sw2;
    const double inv_sw = 1.0 / sw;
    const double denom2 = (n_eff + ALPHA) * (n_eff + ALPHA);
    const double c_off = (n_eff * n_eff) / denom2;
    const double c_cr  = (n_eff * ALPHA) / denom2;
    const double c_bg  = (ALPHA * ALPHA) / denom2;
    auto eval_m = [&](int g) -> double {
        const double lam = 0.05 + (double)g * (1.75 / 43.0);
        double eg[400];
        for (int a = 0; a < 20; ++a)
            for (int b = 0; b < 20; ++b)
                eg[a * 20 + b] = std::exp(lam * (double)b62_T[a * 20 + b]);
        double m_all = 0.0, m_qbg = 0.0, m_bgt = 0.0, m_bg = 0.0, m_diag = 0.0;
        for (int a = 0; a < 20; ++a) {
            const double* ega = eg + a * 20;
            double s_t = 0.0, s_b = 0.0;
            for (int b = 0; b < 20; ++b) { s_t += ct[b] * ega[b]; s_b += AA_BG[b] * ega[b]; }
            m_all += cq[a] * s_t;
            m_qbg += (cq[a] * inv_sw) * s_b;
            m_bgt += AA_BG[a] * (s_t * inv_sw);
            m_bg  += AA_BG[a] * s_b;
        }
        for (size_t i = 0; i < M; ++i) {
            if (wv[i] <= 0.0) continue;
            const auto& stp = hsp_steps[M - 1 - i];
            m_diag += (wv[i] * wv[i]) * eg[(int)stp.qa * 20 + (int)stp.ta];
        }
        const double m_off = std::max(0.0, (m_all - m_diag) / den_off);
        return c_off * m_off + c_cr * (m_qbg + m_bgt) + c_bg * m_bg;
    };
    double lam_star = 1.80;
    if (eval_m(0) >= 1.0) {
        lam_star = 0.05;
    } else if (eval_m(43) >= 1.0) {
        int lo = 0, hi = 43;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (eval_m(mid) >= 1.0) hi = mid; else lo = mid;
        }
        const double m_lo = eval_m(lo), m_hi = eval_m(hi);
        const double dm = m_hi - m_lo;
        const double l_lo = 0.05 + (double)lo * (1.75 / 43.0);
        const double l_hi = 0.05 + (double)hi * (1.75 / 43.0);
        lam_star = (dm > 1e-12) ? (l_lo + (1.0 - m_lo) / dm * (l_hi - l_lo)) : l_lo;
    }
    return (float)std::min(1.0, std::max(0.05, lam_star / LAM_REF));
}

void fsw3_v2_traceback_batch_hsp_sym_cpp(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat,
    const uint16_t* t_rvq_flat, const uint8_t* t_bias_flat,
    const float* rvq_cb_T, const float* b62_T, const float* m3di,
    float go, float ge, float fs, float stop_pen,
    int32_t q_stride,
    const int8_t* q_3di_prof_flat,
    int32_t* out_tb,
    float* out_mgf,
    const int8_t* q_dm_i8_flat,
    const int8_t* q_dp_i8_flat
) {
    if (P <= 0) return;
    const bool has_sym_pp = (q_dm_i8_flat != nullptr && q_dp_i8_flat != nullptr);
    _TokV2TbCtx sym_ctx{};
    sym_ctx.q_dm_i8 = has_sym_pp ? q_dm_i8_flat : nullptr;
    sym_ctx.q_dp_i8 = has_sym_pp ? q_dp_i8_flat : nullptr;
    const _TokV2TbCtx* sym_ptr = has_sym_pp ? &sym_ctx : nullptr;
    const bool has_tb = (t_bias_flat != nullptr);
    const int32_t qs_step = (q_stride == 1) ? 1 : 3;
    // INFRA/TILE Griewank strip heights (multiples of 8; provably bit-identical output across any multiple of 8)
    constexpr int32_t TB_STRIP = 128;
    constexpr int32_t TB_SUPER = 4096;
    // One strip while the plain byte table is no larger than the inner checkpoints it would replace (32 x 64 B per column).
    constexpr int32_t TB_SINGLE = (TB_SUPER / TB_STRIP) * 16 * (int32_t)sizeof(float);

    _parallax_parallel_chunks(P, 16, [&](auto&& _next) {
        std::vector<float> ring_state, outer_ckpt, inner_ckpt;
        std::vector<uint8_t> bt_strip;

        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t k = _b0; k < _b1; ++k) {
            int32_t* row = out_tb + (int64_t)k * 9;
            for (int z = 0; z < 9; ++z) row[z] = 0;

            int32_t qi = pair_q_idx[k], ti = pair_t_idx[k];
            int64_t qs = q_offsets[qi] + pair_q_off[k];
            int32_t Lq = pair_q_len[k];
            int64_t ts = t_offsets[ti];
            int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
            if (Lq < qs_step || Lt < 1) continue;

            const size_t stride = (size_t)(Lt + 1);
            const size_t ring_floats = 16 * stride;
            if (ring_state.size() < ring_floats) ring_state.resize(ring_floats);
            std::fill(ring_state.begin(), ring_state.begin() + 8 * stride, 0.0f);
            std::fill(ring_state.begin() + 8 * stride, ring_state.begin() + ring_floats, -1e9f);

            const uint8_t* q_aa = q_aa_flat + qs; const uint8_t* q_3d = q_3di_flat + qs;
            const float* q_al = q_alpha_flat + qs; const float* q_bi = q_bias_flat + qs;
            const uint8_t* t_aa = t_aa_flat + ts; const uint8_t* t_3d = t_3di_flat + ts;
            const uint16_t* t_rvq = t_rvq_flat + ts;
            const uint8_t* t_bi = has_tb ? (t_bias_flat + ts) : nullptr;

            const bool single = (Lq <= TB_SINGLE);
            const int32_t strip_rows = single ? Lq : TB_STRIP;
            if (bt_strip.size() < (size_t)strip_rows * stride) bt_strip.resize((size_t)strip_rows * stride);

            float best = 0.0f; int32_t bi = 0, bj = 0;
            if (single) {
                _fsw3_tb_forward_range(
                    0, Lq, Lt, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi, t_aa, t_3d, t_rvq, t_bi, has_tb,
                    rvq_cb_T, b62_T, m3di, go, ge, fs, stop_pen, q_3di_prof_flat,
                    ring_state.data(), bt_strip.data(), 0, nullptr, &best, &bi, &bj, sym_ptr
                );
            } else {
                const size_t n_outer = (size_t)((Lq + TB_SUPER - 1) / TB_SUPER);
                if (outer_ckpt.size() < n_outer * ring_floats) outer_ckpt.resize(n_outer * ring_floats);
                _fsw3_tb_forward_range(
                    0, Lq, Lt, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi, t_aa, t_3d, t_rvq, t_bi, has_tb,
                    rvq_cb_T, b62_T, m3di, go, ge, fs, stop_pen, q_3di_prof_flat,
                    ring_state.data(), nullptr, TB_SUPER, outer_ckpt.data(), &best, &bi, &bj, sym_ptr
                );
            }

            if (best <= 0.0f || bj == 0) {
                if ((outer_ckpt.capacity() + inner_ckpt.capacity()) * sizeof(float) > (4ULL << 20)) {
                    std::vector<float>().swap(outer_ckpt);
                    std::vector<float>().swap(inner_ckpt);
                    std::vector<uint8_t>().swap(bt_strip);
                }
                continue;
            }

            int32_t loaded_super = single ? 0 : -1;
            int32_t loaded_strip = single ? 0 : -1;
            int32_t strip_i0 = 0;

            int32_t ci = bi, cj = bj, q_end = bi, t_end = bj - 1, q_start = bi, t_start = bj - 1;
            int32_t alen = 0, n_id = 0, n_mm = 0, n_go = 0, n_fs = 0, state = 0;
            float* hc = out_mgf ? (out_mgf + (size_t)k) : nullptr;
            if (hc) *hc = 1.0f;
            struct _HspStep { uint8_t qa; uint8_t ta; float dv; };
            std::vector<_HspStep> hsp_steps;
            if (hc) hsp_steps.reserve((size_t)std::min(Lq, Lt));
            while (ci >= 0 && cj >= 1) {
                if (!single) {
                    int32_t sup = ci / TB_SUPER;
                    int32_t stp = (ci - sup * TB_SUPER) / TB_STRIP;
                    if (sup != loaded_super) {
                        int32_t sup_i0 = sup * TB_SUPER;
                        int32_t sup_i1 = std::min(bi + 1, sup_i0 + TB_SUPER);
                        size_t n_in = (size_t)((sup_i1 - sup_i0 + TB_STRIP - 1) / TB_STRIP);
                        if (inner_ckpt.size() < n_in * ring_floats) inner_ckpt.resize(n_in * ring_floats);
                        std::memcpy(ring_state.data(), outer_ckpt.data() + (size_t)sup * ring_floats, ring_floats * sizeof(float));
                        _fsw3_tb_forward_range(
                            sup_i0, sup_i1, cj, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi, t_aa, t_3d, t_rvq, t_bi, has_tb,
                            rvq_cb_T, b62_T, m3di, go, ge, fs, stop_pen, q_3di_prof_flat,
                            ring_state.data(), nullptr, TB_STRIP, inner_ckpt.data(), nullptr, nullptr, nullptr, sym_ptr
                        );
                        loaded_super = sup;
                        loaded_strip = -1;
                    }
                    if (stp != loaded_strip) {
                        strip_i0 = sup * TB_SUPER + stp * TB_STRIP;
                        int32_t strip_i1 = std::min(bi + 1, strip_i0 + TB_STRIP);
                        std::memcpy(ring_state.data(), inner_ckpt.data() + (size_t)stp * ring_floats, ring_floats * sizeof(float));
                        _fsw3_tb_forward_range(
                            strip_i0, strip_i1, cj, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi, t_aa, t_3d, t_rvq, t_bi, has_tb,
                            rvq_cb_T, b62_T, m3di, go, ge, fs, stop_pen, q_3di_prof_flat,
                            ring_state.data(), bt_strip.data(), 0, nullptr, nullptr, nullptr, nullptr, sym_ptr
                        );
                        loaded_strip = stp;
                    }
                }
                uint8_t packed = bt_strip[(size_t)(ci - strip_i0) * stride + cj];
                if (state == 0) {
                    uint8_t code = packed & 0x07;
                    if (code == 0) break;
                    if (code <= 3) {
                        q_start = ci; t_start = cj - 1; ++alen;
                        const uint8_t qa_c = q_aa[ci], ta_c = t_aa[cj - 1];
                        if (qa_c == ta_c && qa_c < 20) ++n_id; else ++n_mm;
                        if (hc) {
                            float sub_c = (qa_c == 20 || ta_c == 20) ? stop_pen : 0.0f;
                            if (qa_c < 20 && ta_c < 20) {
                                const uint16_t rv = t_rvq[cj - 1];
                                const float rg = g_cpu_rvq_conf[(t_3d[cj - 1] >> 5) & 7];
                                const int r0 = rv & 15, r1 = 16 + ((rv >> 4) & 15), r2 = 32 + ((rv >> 8) & 15), r3 = 48 + ((rv >> 12) & 15);
                                const float dm_qa = rg * (rvq_cb_T[(size_t)qa_c * 64 + r0]
                                                        + rvq_cb_T[(size_t)qa_c * 64 + r1]
                                                        + rvq_cb_T[(size_t)qa_c * 64 + r2]
                                                        + rvq_cb_T[(size_t)qa_c * 64 + r3]);
                                if (has_sym_pp) {
                                    const int8_t* qdm_r = q_dm_i8_flat + (int64_t)(qs + ci) * 20;
                                    const int8_t* qdp_r = q_dp_i8_flat + (int64_t)(qs + ci) * 20;
                                    int32_t cov_i32 = 0;
                                    for (int x = 0; x < 20; ++x) {
                                        const float* rx = rvq_cb_T + (size_t)x * 64;
                                        const float dmx = rg * (rx[r0] + rx[r1] + rx[r2] + rx[r3]);
                                        cov_i32 += (int32_t)qdp_r[x] * (int32_t)(int)std::nearbyintf(std::min(127.0f, std::max(-127.0f, dmx * 32.0f)));
                                    }
                                    sub_c = ((b62_T[(size_t)qa_c * 20 + ta_c] + dm_qa) + (float)qdm_r[ta_c] * 0.03125f) + (float)cov_i32 * (1.0f / 4064.0f);
                                } else {
                                    sub_c = b62_T[(size_t)qa_c * 20 + ta_c] + dm_qa;
                                }
                            }
                            if (code == 2 || code == 3) sub_c -= fs;
                            hsp_steps.push_back({qa_c, ta_c, sub_c});
                        }
                        if (code == 2 || code == 3) { ++n_fs; ++n_go; }
                        int32_t step_i = (code == 1) ? qs_step : ((code == 2) ? 2 : 4);
                        if (ci < step_i || cj == 1) break;
                        ci -= step_i; --cj;
                    } else if (code == 4) { ++n_go; state = 4; }
                    else { ++n_go; state = 5; }
                } else if (state == 4) {
                    q_start = ci; t_start = cj - 1; ++alen;
                    bool keep_e = (packed & 0x08) != 0;
                    if (hc && !hsp_steps.empty()) hsp_steps.back().dv -= (keep_e ? ge : go);
                    if (cj <= 1) break;
                    --cj; state = keep_e ? 4 : 0;
                } else {
                    q_start = ci; t_start = cj - 1; ++alen;
                    bool keep_i = (packed & 0x10) != 0;
                    if (hc && !hsp_steps.empty()) hsp_steps.back().dv -= (keep_i ? ge : go);
                    if (ci < qs_step) break;
                    ci -= qs_step; state = keep_i ? 5 : 0;
                }
            }
            if (hc && !hsp_steps.empty()) {
                // Exact symmetric bidirectional Laplace-EMA score-energy U-statistic MGF (i != j):
                // removes homologous self-coincidence bias with zero thresholds & exact Q <-> T symmetry!
                static constexpr double AA_BG[20] = {
                    0.082557790212029011, 0.013809667007465849, 0.05463824808962154,  0.067247070559990796,
                    0.038627039749064597, 0.070749521453165043, 0.02271590201942968,  0.059141397641435445,
                    0.058040626509228609, 0.096567601235306638, 0.024116881259112287, 0.040628440791634211,
                    0.047433205081428974, 0.039327528437583324, 0.055338736778140267, 0.066546581871472069,
                    0.053637545705691576, 0.068648055387608861, 0.011007705734132898, 0.029220454476458359,
                };
                static constexpr double ALPHA = 17.969161926927114;
                static constexpr double GAMMA = 0.94586928298854656;
                static constexpr double LAM_REF = 0.91548740845250054;
                const size_t M = hsp_steps.size();
                std::vector<double> fwd(M), nf(M), wv(M, 0.0);
                double sf = 0.0, snf = 0.0;
                for (size_t i = 0; i < M; ++i) {
                    const double d = (double)hsp_steps[M - 1 - i].dv;
                    sf = GAMMA * sf + d; snf = GAMMA * snf + 1.0;
                    fwd[i] = sf; nf[i] = snf;
                }
                double cq[20] = {}, ct[20] = {}, sw = 0.0, sw2 = 0.0;
                double sb = 0.0, snb = 0.0;
                for (size_t i = M; i-- > 0;) {
                    const auto& stp = hsp_steps[M - 1 - i];
                    const double d = (double)stp.dv;
                    sb = GAMMA * sb + d; snb = GAMMA * snb + 1.0;
                    const double sl = (fwd[i] + sb - d) / std::max(1.0, nf[i] + snb - 1.0);
                    const double w = (sl > 0.0) ? (sl * sl) : 0.0;
                    if (w > 0.0 && stp.qa < 20 && stp.ta < 20) {
                        wv[i] = w; cq[stp.qa] += w; ct[stp.ta] += w;
                        sw += w; sw2 += w * w;
                    }
                }
                const double den_off = sw * sw - sw2;
                if (sw > 0.0 && sw2 > 0.0 && den_off > 1e-12) {
                    const double n_eff = (sw * sw) / sw2;
                    const double inv_sw = 1.0 / sw;
                    const double denom2 = (n_eff + ALPHA) * (n_eff + ALPHA);
                    const double c_off = (n_eff * n_eff) / denom2;
                    const double c_cr  = (n_eff * ALPHA) / denom2;
                    const double c_bg  = (ALPHA * ALPHA) / denom2;
                    auto eval_m = [&](int g) -> double {
                        const double lam = 0.05 + (double)g * (1.75 / 43.0);
                        double eg[400];
                        for (int a = 0; a < 20; ++a)
                            for (int b = 0; b < 20; ++b)
                                eg[a * 20 + b] = std::exp(lam * (double)b62_T[a * 20 + b]);
                        double m_all = 0.0, m_qbg = 0.0, m_bgt = 0.0, m_bg = 0.0, m_diag = 0.0;
                        for (int a = 0; a < 20; ++a) {
                            const double* ega = eg + a * 20;
                            double s_t = 0.0, s_b = 0.0;
                            for (int b = 0; b < 20; ++b) { s_t += ct[b] * ega[b]; s_b += AA_BG[b] * ega[b]; }
                            m_all += cq[a] * s_t;
                            m_qbg += (cq[a] * inv_sw) * s_b;
                            m_bgt += AA_BG[a] * (s_t * inv_sw);
                            m_bg  += AA_BG[a] * s_b;
                        }
                        for (size_t i = 0; i < M; ++i) {
                            if (wv[i] <= 0.0) continue;
                            const auto& stp = hsp_steps[M - 1 - i];
                            m_diag += (wv[i] * wv[i]) * eg[(int)stp.qa * 20 + (int)stp.ta];
                        }
                        const double m_off = std::max(0.0, (m_all - m_diag) / den_off);
                        return c_off * m_off + c_cr * (m_qbg + m_bgt) + c_bg * m_bg;
                    };
                    double lam_star = 1.80;
                    if (eval_m(0) >= 1.0) {
                        lam_star = 0.05;
                    } else if (eval_m(43) >= 1.0) {
                        int lo = 0, hi = 43;
                        while (hi - lo > 1) {
                            const int mid = (lo + hi) >> 1;
                            if (eval_m(mid) >= 1.0) hi = mid; else lo = mid;
                        }
                        const double m_lo = eval_m(lo), m_hi = eval_m(hi);
                        const double dm = m_hi - m_lo;
                        const double l_lo = 0.05 + (double)lo * (1.75 / 43.0);
                        const double l_hi = 0.05 + (double)hi * (1.75 / 43.0);
                        lam_star = (dm > 1e-12) ? (l_lo + (1.0 - m_lo) / dm * (l_hi - l_lo)) : l_lo;
                    }
                    *hc = (float)std::min(1.0, std::max(0.05, lam_star / LAM_REF));
                }
            }
            row[0] = q_start; row[1] = q_end; row[2] = t_start; row[3] = t_end;
            row[4] = alen; row[5] = n_id; row[6] = n_mm; row[7] = n_go; row[8] = n_fs;

            if ((outer_ckpt.capacity() + inner_ckpt.capacity()) * sizeof(float) > (4ULL << 20)) {
                std::vector<float>().swap(outer_ckpt);
                std::vector<float>().swap(inner_ckpt);
                std::vector<uint8_t>().swap(bt_strip);
            }
        }
    });
}

void fsw3_v2_traceback_batch_hsp_cpp(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat,
    const uint16_t* t_rvq_flat, const uint8_t* t_bias_flat,
    const float* rvq_cb_T, const float* b62_T, const float* m3di,
    float go, float ge, float fs, float stop_pen,
    int32_t q_stride,
    const int8_t* q_3di_prof_flat,
    int32_t* out_tb,
    float* out_mgf
) {
    fsw3_v2_traceback_batch_hsp_sym_cpp(
        P, pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat,
        rvq_cb_T, b62_T, m3di, go, ge, fs, stop_pen, q_stride,
        q_3di_prof_flat, out_tb, out_mgf, nullptr, nullptr
    );
}

void fsw3_v2_traceback_batch_cpp(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat,
    const uint16_t* t_rvq_flat, const uint8_t* t_bias_flat,
    const float* rvq_cb_T, const float* b62_T, const float* m3di,
    float go, float ge, float fs, float stop_pen,
    int32_t q_stride,
    const int8_t* q_3di_prof_flat,
    int32_t* out_tb
) {
    fsw3_v2_traceback_batch_hsp_cpp(
        P, pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat,
        rvq_cb_T, b62_T, m3di, go, ge, fs, stop_pen, q_stride, q_3di_prof_flat,
        out_tb, nullptr);
}

// =============================================================================
// 3B. BOUNDING-BOX ALIGNED-COLUMN TRACEBACK KERNEL (ITERATIVE 3DI PROFILES)
//     Reuses _fsw3_tb_forward_range (t3d < 20 guarded, TB_SINGLE fast path,
//     cj replay truncation, slice-clamped writes, and scratch shrink-back).
// =============================================================================
void fsw3_trace_box_columns_batch_cpp(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int32_t* pair_t_off, const int32_t* pair_t_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat,
    const uint16_t* t_rvq_flat, const uint8_t* t_bias_flat,
    const float* rvq_cb_T, const float* b62_T, const float* m3di,
    float go, float ge, float fs, float stop_pen,
    int32_t q_stride,
    const int8_t* q_3di_prof_flat,
    const int64_t* out_col_offsets,
    int32_t* out_col_counts,
    int32_t* out_q_pos,
    int32_t* out_t_pos
) {
    if (P <= 0) return;
    const bool has_tb = (t_bias_flat != nullptr);
    const int32_t qs_step = (q_stride == 1) ? 1 : 3;
    constexpr int32_t TB_STRIP = 128;
    constexpr int32_t TB_SUPER = 4096;
    constexpr int32_t TB_SINGLE = (TB_SUPER / TB_STRIP) * 16 * (int32_t)sizeof(float);

    _parallax_parallel_chunks(P, 16, [&](auto&& _next) {
        std::vector<float> ring_state, outer_ckpt, inner_ckpt;
        std::vector<uint8_t> bt_strip;
        std::vector<int32_t> tmp_q, tmp_t;

        auto maybe_shrink = [&]() {
            if ((outer_ckpt.capacity() + inner_ckpt.capacity()) * sizeof(float) > (4ULL << 20)
                || bt_strip.capacity() > (8ULL << 20)) {
                std::vector<float>().swap(outer_ckpt);
                std::vector<float>().swap(inner_ckpt);
                std::vector<uint8_t>().swap(bt_strip);
            }
        };

        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t k = _b0; k < _b1; ++k) {
            out_col_counts[k] = 0;
            int32_t qi = pair_q_idx[k], ti = pair_t_idx[k];
            int32_t qb0 = pair_q_off[k], Lq = pair_q_len[k];
            int32_t tb0 = pair_t_off[k], Lt = pair_t_len[k];
            int64_t cap = out_col_offsets[k + 1] - out_col_offsets[k];
            if (qi < 0 || ti < 0 || qb0 < 0 || tb0 < 0 || Lq < qs_step || Lt < 1 || cap <= 0) continue;
            int64_t q_base = q_offsets[qi], q_lim = q_offsets[qi + 1];
            int64_t t_base = t_offsets[ti], t_lim = t_offsets[ti + 1];
            if (q_base + (int64_t)qb0 + (int64_t)Lq > q_lim || t_base + (int64_t)tb0 + (int64_t)Lt > t_lim) continue;

            int64_t qs = q_base + qb0;
            int64_t ts = t_base + tb0;

            const size_t stride = (size_t)(Lt + 1);
            const size_t ring_floats = 16 * stride;
            if (ring_state.size() < ring_floats) ring_state.resize(ring_floats);
            std::fill(ring_state.begin(), ring_state.begin() + 8 * stride, 0.0f);
            std::fill(ring_state.begin() + 8 * stride, ring_state.begin() + ring_floats, -1e9f);

            const uint8_t* q_aa = q_aa_flat + qs; const uint8_t* q_3d = q_3di_flat + qs;
            const float* q_al = q_alpha_flat + qs; const float* q_bi = q_bias_flat + qs;
            const uint8_t* t_aa = t_aa_flat + ts; const uint8_t* t_3d = t_3di_flat + ts;
            const uint16_t* t_rvq = t_rvq_flat + ts;
            const uint8_t* t_bi = has_tb ? (t_bias_flat + ts) : nullptr;

            const bool single = (Lq <= TB_SINGLE);
            const int32_t strip_rows = single ? Lq : TB_STRIP;
            if (bt_strip.size() < (size_t)strip_rows * stride) bt_strip.resize((size_t)strip_rows * stride);

            float best = 0.0f; int32_t bi = 0, bj = 0;
            if (single) {
                _fsw3_tb_forward_range(
                    0, Lq, Lt, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi, t_aa, t_3d, t_rvq, t_bi, has_tb,
                    rvq_cb_T, b62_T, m3di, go, ge, fs, stop_pen, q_3di_prof_flat,
                    ring_state.data(), bt_strip.data(), 0, nullptr, &best, &bi, &bj
                );
            } else {
                const size_t n_outer = (size_t)((Lq + TB_SUPER - 1) / TB_SUPER);
                if (outer_ckpt.size() < n_outer * ring_floats) outer_ckpt.resize(n_outer * ring_floats);
                _fsw3_tb_forward_range(
                    0, Lq, Lt, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi, t_aa, t_3d, t_rvq, t_bi, has_tb,
                    rvq_cb_T, b62_T, m3di, go, ge, fs, stop_pen, q_3di_prof_flat,
                    ring_state.data(), nullptr, TB_SUPER, outer_ckpt.data(), &best, &bi, &bj
                );
            }

            if (best <= 0.0f || bj == 0) {
                maybe_shrink();
                continue;
            }

            int32_t loaded_super = single ? 0 : -1;
            int32_t loaded_strip = single ? 0 : -1;
            int32_t strip_i0 = 0;
            tmp_q.clear(); tmp_t.clear();

            int32_t ci = bi, cj = bj, state = 0;
            while (ci >= 0 && cj >= 1) {
                if (!single) {
                    int32_t sup = ci / TB_SUPER;
                    int32_t stp = (ci - sup * TB_SUPER) / TB_STRIP;
                    if (sup != loaded_super) {
                        int32_t sup_i0 = sup * TB_SUPER;
                        int32_t sup_i1 = std::min(bi + 1, sup_i0 + TB_SUPER);
                        size_t n_in = (size_t)((sup_i1 - sup_i0 + TB_STRIP - 1) / TB_STRIP);
                        if (inner_ckpt.size() < n_in * ring_floats) inner_ckpt.resize(n_in * ring_floats);
                        std::memcpy(ring_state.data(), outer_ckpt.data() + (size_t)sup * ring_floats, ring_floats * sizeof(float));
                        _fsw3_tb_forward_range(
                            sup_i0, sup_i1, cj, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi, t_aa, t_3d, t_rvq, t_bi, has_tb,
                            rvq_cb_T, b62_T, m3di, go, ge, fs, stop_pen, q_3di_prof_flat,
                            ring_state.data(), nullptr, TB_STRIP, inner_ckpt.data(), nullptr, nullptr, nullptr
                        );
                        loaded_super = sup;
                        loaded_strip = -1;
                    }
                    if (stp != loaded_strip) {
                        strip_i0 = sup * TB_SUPER + stp * TB_STRIP;
                        int32_t strip_i1 = std::min(bi + 1, strip_i0 + TB_STRIP);
                        std::memcpy(ring_state.data(), inner_ckpt.data() + (size_t)stp * ring_floats, ring_floats * sizeof(float));
                        _fsw3_tb_forward_range(
                            strip_i0, strip_i1, cj, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi, t_aa, t_3d, t_rvq, t_bi, has_tb,
                            rvq_cb_T, b62_T, m3di, go, ge, fs, stop_pen, q_3di_prof_flat,
                            ring_state.data(), bt_strip.data(), 0, nullptr, nullptr, nullptr, nullptr
                        );
                        loaded_strip = stp;
                    }
                }
                uint8_t packed = bt_strip[(size_t)(ci - strip_i0) * stride + cj];
                if (state == 0) {
                    uint8_t code = packed & 0x07;
                    if (code == 0) break;
                    if (code <= 3) {
                        tmp_q.push_back(qb0 + ci);
                        tmp_t.push_back(tb0 + cj - 1);
                        int32_t step_i = (code == 1) ? qs_step : ((code == 2) ? 2 : 4);
                        if (ci < step_i || cj == 1) break;
                        ci -= step_i; --cj;
                    } else if (code == 4) { state = 4; }
                    else { state = 5; }
                } else if (state == 4) {
                    bool keep_e = (packed & 0x08) != 0;
                    if (cj <= 1) break;
                    --cj; state = keep_e ? 4 : 0;
                } else {
                    bool keep_i = (packed & 0x10) != 0;
                    if (ci < qs_step) break;
                    ci -= qs_step; state = keep_i ? 5 : 0;
                }
            }
            const int64_t total_m = (int64_t)tmp_q.size();
            const int32_t n_m = (int32_t)std::min<int64_t>(total_m, cap);
            out_col_counts[k] = n_m;
            int64_t base_o = out_col_offsets[k];
            for (int32_t m = 0; m < n_m; ++m) {
                out_q_pos[base_o + m] = tmp_q[total_m - 1 - m];
                out_t_pos[base_o + m] = tmp_t[total_m - 1 - m];
            }
            maybe_shrink();
        }
    });
}


// =============================================================================
// 4. UNGATED CONTINUOUS C++ OPENMP NEWTON-RAPHSON YU-ALTSCHUL SOLVER
//    Zero KL gate: evaluates exact MGF convexity M_qt(lam_bg) <= 1.0 on every pair.
// =============================================================================
static inline double _mgf_root_newton_cpp(const double* pi_q, const float* t_pssm, int32_t Lt) {
    double exp_s = 0.0;
    for (int32_t j = 0; j < Lt; ++j) {
        const float* row = t_pssm + (size_t)j * 20;
        double re = 0.0;
        for (int a = 0; a < 20; ++a) re += pi_q[a] * (double)row[a];
        exp_s += re;
    }
    exp_s /= (double)Lt;
    // Exact Karlin-Altschul mathematical domain boundary: positive root exists iff E[S] < 0
    if (exp_s >= -1e-6) return 0.05;

    double lo = 0.02, hi = 3.0;
    double x = 0.90;
    const double inv_Lt = 1.0 / (double)Lt;
    for (int it = 0; it < 20; ++it) {
        double f = 0.0, df = 0.0;
        for (int32_t j = 0; j < Lt; ++j) {
            const float* row = t_pssm + (size_t)j * 20;
            for (int a = 0; a < 20; ++a) {
                double s = (double)row[a];
                double v = x * s;
                if (v > 25.0) v = 25.0;
                double w = pi_q[a] * std::exp(v);
                f += w;
                df += w * s;
            }
        }
        f = f * inv_Lt - 1.0;
        df *= inv_Lt;
        if (std::fabs(f) < 1e-7) return x;
        if (f > 0.0) hi = x; else lo = x;
        if (hi - lo < 1e-6) return 0.5 * (lo + hi);
        double x_new = (std::fabs(df) > 1e-12) ? (x - f / df) : (0.5 * (lo + hi));
        if (x_new <= lo || x_new >= hi) x = 0.5 * (lo + hi);
        else x = x_new;
    }
    return x;
}

static inline double _mgf_root_newton_rvq_cpp(
    const double* pi_q, const float* t_pssm, const uint8_t* v_ta, const uint16_t* v_rc,
    int32_t nv, const float* b62, const float* rvq_cb, double max_s
) {
    if (nv <= 84) return _mgf_root_newton_cpp(pi_q, t_pssm, nv);
    double exp_s = 0.0;
    for (int32_t j = 0; j < nv; ++j) {
        const float* row = t_pssm + (size_t)j * 20;
        double re = 0.0;
        for (int a = 0; a < 20; ++a) re += pi_q[a] * (double)row[a];
        exp_s += re;
    }
    exp_s /= (double)nv;
    if (exp_s >= -1e-6) return 0.05;

    double lo = 0.02, hi = 3.0, x = 0.90;
    const double inv_nv = 1.0 / (double)nv;
    double eb[400], ec0[320], ec1[320], ec2[320], ec3[320];
    for (int it = 0; it < 20; ++it) {
        double f = 0.0, df = 0.0;
        if (x * max_s <= 25.0) {
            for (int ta = 0; ta < 20; ++ta) {
                const float* br = b62 + ta * 20;
                double* er = eb + ta * 20;
                for (int a = 0; a < 20; ++a) er[a] = pi_q[a] * std::exp(x * (double)br[a]);
            }
            for (int c = 0; c < 16; ++c) {
                for (int a = 0; a < 20; ++a) {
                    ec0[c * 20 + a] = std::exp(x * (double)rvq_cb[(c) * 20 + a]);
                    ec1[c * 20 + a] = std::exp(x * (double)rvq_cb[(16 + c) * 20 + a]);
                    ec2[c * 20 + a] = std::exp(x * (double)rvq_cb[(32 + c) * 20 + a]);
                    ec3[c * 20 + a] = std::exp(x * (double)rvq_cb[(48 + c) * 20 + a]);
                }
            }
            for (int32_t j = 0; j < nv; ++j) {
                const double* ebr = eb + (int)v_ta[j] * 20;
                uint16_t rc = v_rc[j];
                const double* e0 = ec0 + (rc & 15) * 20;
                const double* e1 = ec1 + ((rc >> 4) & 15) * 20;
                const double* e2 = ec2 + ((rc >> 8) & 15) * 20;
                const double* e3 = ec3 + ((rc >> 12) & 15) * 20;
                const float* row = t_pssm + (size_t)j * 20;
                for (int a = 0; a < 20; ++a) {
                    double w = ebr[a] * e0[a] * e1[a] * e2[a] * e3[a];
                    f += w;
                    df += w * (double)row[a];
                }
            }
        } else {
            for (int32_t j = 0; j < nv; ++j) {
                const float* row = t_pssm + (size_t)j * 20;
                for (int a = 0; a < 20; ++a) {
                    double s = (double)row[a];
                    double v = x * s; if (v > 25.0) v = 25.0;
                    double w = pi_q[a] * std::exp(v);
                    f += w; df += w * s;
                }
            }
        }
        f = f * inv_nv - 1.0;
        df *= inv_nv;
        if (std::fabs(f) < 1e-7) return x;
        if (f > 0.0) hi = x; else lo = x;
        if (hi - lo < 1e-6) return 0.5 * (lo + hi);
        double x_new = (std::fabs(df) > 1e-12) ? (x - f / df) : (0.5 * (lo + hi));
        if (x_new <= lo || x_new >= hi) x = 0.5 * (lo + hi);
        else x = x_new;
    }
    return x;
}

void solve_yu_altschul_batch_cpp(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint16_t* t_rvq_flat,
    const float* rvq_cb, const float* b62, const float* aa_bg_f32,
    float lam0, int32_t is_protein, float* out
) {
    if (P <= 0) return;
    double bg[20];
    for (int a = 0; a < 20; ++a) bg[a] = (double)aa_bg_f32[a];
    double max_b = -1e9;
    for (int i = 0; i < 400; ++i) max_b = std::max(max_b, (double)b62[i]);
    double max_s = max_b;
    for (int s = 0; s < 4; ++s) {
        double mc = -1e9;
        for (int i = 0; i < 320; ++i) mc = std::max(mc, (double)rvq_cb[(s * 16) * 20 + i]);
        max_s += mc;
    }

    std::vector<int32_t> uniq_t(pair_t_idx, pair_t_idx + P);
    std::sort(uniq_t.begin(), uniq_t.end());
    uniq_t.erase(std::unique(uniq_t.begin(), uniq_t.end()), uniq_t.end());
    int32_t U = (int32_t)uniq_t.size();
    std::vector<double> u_lam_bg(U, 0.0);
    std::vector<double> u_avg_exp((size_t)U * 20, 0.0);

    _parallax_parallel_chunks(U, 16, [&](auto&& _next) {
        std::vector<float> t_pssm;
        std::vector<uint8_t> v_ta;
        std::vector<uint16_t> v_rc;
        double eb[400], ec0[320], ec1[320], ec2[320], ec3[320];
        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t ui = _b0; ui < _b1; ++ui) {
            int32_t ti = uniq_t[ui];
            int64_t ts = t_offsets[ti]; int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
            if (Lt <= 0) continue;
            if (t_pssm.size() < (size_t)Lt * 20) { t_pssm.resize((size_t)Lt * 20); v_ta.resize(Lt); v_rc.resize(Lt); }
            int32_t nv = 0;
            for (int32_t j = 0; j < Lt; ++j) {
                int ta = t_aa_flat[ts + j]; if (ta >= 20) continue;
                uint16_t rc = t_rvq_flat[ts + j];
                v_ta[nv] = (uint8_t)ta; v_rc[nv] = rc;
                const float* br = b62 + ta * 20;
                const float* c0 = rvq_cb + (rc & 15) * 20;
                const float* c1 = rvq_cb + (16 + ((rc >> 4) & 15)) * 20;
                const float* c2 = rvq_cb + (32 + ((rc >> 8) & 15)) * 20;
                const float* c3 = rvq_cb + (48 + ((rc >> 12) & 15)) * 20;
                float* dst = t_pssm.data() + (size_t)nv * 20;
                for (int a = 0; a < 20; ++a) dst[a] = br[a] + c0[a] + c1[a] + c2[a] + c3[a];
                ++nv;
            }
            if (nv <= 0) continue;
            double lb = _mgf_root_newton_rvq_cpp(bg, t_pssm.data(), v_ta.data(), v_rc.data(), nv, b62, rvq_cb, max_s);
            u_lam_bg[ui] = lb;
            if (lb > 1e-6) {
                double* ae = u_avg_exp.data() + (size_t)ui * 20;
                const double inv_Lt = 1.0 / (double)nv;
                if (nv > 84 && lb * max_s <= 25.0) {
                    for (int i = 0; i < 400; ++i) eb[i] = std::exp(lb * (double)b62[i]);
                    for (int i = 0; i < 320; ++i) {
                        ec0[i] = std::exp(lb * (double)rvq_cb[i]);
                        ec1[i] = std::exp(lb * (double)rvq_cb[320 + i]);
                        ec2[i] = std::exp(lb * (double)rvq_cb[640 + i]);
                        ec3[i] = std::exp(lb * (double)rvq_cb[960 + i]);
                    }
                    for (int32_t j = 0; j < nv; ++j) {
                        const double* ebr = eb + (int)v_ta[j] * 20;
                        uint16_t rc = v_rc[j];
                        const double* e0 = ec0 + (rc & 15) * 20;
                        const double* e1 = ec1 + ((rc >> 4) & 15) * 20;
                        const double* e2 = ec2 + ((rc >> 8) & 15) * 20;
                        const double* e3 = ec3 + ((rc >> 12) & 15) * 20;
                        for (int a = 0; a < 20; ++a) ae[a] += ebr[a] * e0[a] * e1[a] * e2[a] * e3[a];
                    }
                } else {
                    for (int32_t j = 0; j < nv; ++j) {
                        const float* row = t_pssm.data() + (size_t)j * 20;
                        for (int a = 0; a < 20; ++a) {
                            double v = lb * (double)row[a]; if (v > 25.0) v = 25.0;
                            ae[a] += std::exp(v);
                        }
                    }
                }
                for (int a = 0; a < 20; ++a) ae[a] *= inv_Lt;
            }
        }
    });

    struct QKey {
        int32_t si, off, len;
        bool operator<(const QKey& o) const {
            if (si != o.si) return si < o.si;
            if (off != o.off) return off < o.off;
            return len < o.len;
        }
        bool operator==(const QKey& o) const { return si == o.si && off == o.off && len == o.len; }
    };
    std::vector<QKey> uniq_q(P);
    for (int32_t k = 0; k < P; ++k) uniq_q[k] = {pair_q_idx[k], pair_q_off[k], pair_q_len[k]};
    std::sort(uniq_q.begin(), uniq_q.end());
    uniq_q.erase(std::unique(uniq_q.begin(), uniq_q.end()), uniq_q.end());
    int32_t Uq = (int32_t)uniq_q.size();
    std::vector<double> u_piq((size_t)Uq * 20, 0.0);
    std::vector<uint8_t> u_qok(Uq, 0);
    _parallax_parallel_chunks(Uq, 64, [&](auto&& _next) {
        int32_t _b0, _b1; while (_next(_b0, _b1))
        for (int32_t uqi = _b0; uqi < _b1; ++uqi) {
            int32_t Lq = uniq_q[uqi].len;
            if (Lq <= 0) continue;
            const uint8_t* qa = q_aa_flat + q_offsets[uniq_q[uqi].si] + uniq_q[uqi].off;
            double q_cnt[20] = {0.0}, q_n = 0.0;
            for (int32_t ii = 0; ii < Lq; ++ii) { int a = qa[ii]; if (a < 20) { q_cnt[a] += 1.0; q_n += 1.0; } }
            if (q_n <= 0.0) continue;
            double l_eff = is_protein ? q_n : (q_n / 3.0);
            double sq = std::sqrt(std::max(1.0, l_eff)), beta = sq / (l_eff + sq), omb = 1.0 - beta;
            double* dst = u_piq.data() + (size_t)uqi * 20;
            for (int a = 0; a < 20; ++a) dst[a] = omb * (q_cnt[a] / q_n) + beta * bg[a];
            u_qok[uqi] = 1;
        }
    });

    _parallax_parallel_chunks(P, 64, [&](auto&& _next) {
        std::vector<float> t_pssm;
        std::vector<uint8_t> v_ta;
        std::vector<uint16_t> v_rc;
        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t k = _b0; k < _b1; ++k) {
            QKey qk{pair_q_idx[k], pair_q_off[k], pair_q_len[k]};
            int32_t uqi = (int32_t)(std::lower_bound(uniq_q.begin(), uniq_q.end(), qk) - uniq_q.begin());
            int32_t ti = pair_t_idx[k];
            int64_t ts = t_offsets[ti]; int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
            if (!u_qok[uqi] || Lt <= 0) { out[k] = lam0; continue; }
            int32_t ui = (int32_t)(std::lower_bound(uniq_t.begin(), uniq_t.end(), ti) - uniq_t.begin());
            double lam_bg = u_lam_bg[ui];
            if (lam_bg <= 1e-6) { out[k] = lam0; continue; }
            const double* pi_q = u_piq.data() + (size_t)uqi * 20;
            const double* ae = u_avg_exp.data() + (size_t)ui * 20;
            double mgf_at_bg = 0.0;
            for (int a = 0; a < 20; ++a) mgf_at_bg += pi_q[a] * ae[a];
            if (mgf_at_bg <= 1.0) { out[k] = lam0; continue; }

            if (t_pssm.size() < (size_t)Lt * 20) { t_pssm.resize((size_t)Lt * 20); v_ta.resize(Lt); v_rc.resize(Lt); }
            int32_t nv = 0;
            for (int32_t j = 0; j < Lt; ++j) {
                int ta = t_aa_flat[ts + j]; if (ta >= 20) continue;
                uint16_t rc = t_rvq_flat[ts + j];
                v_ta[nv] = (uint8_t)ta; v_rc[nv] = rc;
                const float* br = b62 + ta * 20;
                const float* c0 = rvq_cb + (rc & 15) * 20;
                const float* c1 = rvq_cb + (16 + ((rc >> 4) & 15)) * 20;
                const float* c2 = rvq_cb + (32 + ((rc >> 8) & 15)) * 20;
                const float* c3 = rvq_cb + (48 + ((rc >> 12) & 15)) * 20;
                float* dst = t_pssm.data() + (size_t)nv * 20;
                for (int a = 0; a < 20; ++a) dst[a] = br[a] + c0[a] + c1[a] + c2[a] + c3[a];
                ++nv;
            }
            if (nv <= 0) { out[k] = lam0; continue; }
            double lam_qt = _mgf_root_newton_rvq_cpp(pi_q, t_pssm.data(), v_ta.data(), v_rc.data(), nv, b62, rvq_cb, max_s);
            double ratio = lam_qt / lam_bg;
            if (ratio < 0.05) ratio = 0.05;
            if (ratio > 1.0) ratio = 1.0;
            out[k] = (float)((double)lam0 * ratio);
        }
    });
}

// =============================================================================
// 5. UNGATED CONTINUOUS C++ OPENMP PRODUCT-MGF JOINT COMPOSITIONAL SOLVER
//    Zero length cutoffs (no Lt < 30, Lq < 90, or q_n < 25 gates!): Dirichlet
//    empirical-Bayes shrinkage smoothly approaches background at small lengths.
// =============================================================================
static inline double _prod_mgf_root_cpp(
    const double* pi_qa, const double* pi_ta, const float* b62,
    const double* pi_q3, const double* pi_t3, const float* m3di, double bias_shift, double al
) {
    double om = 1.0 - al;
    double ea = 0.0, e3 = 0.0;
    for (int a = 0; a < 20; ++a) {
        double pqa = pi_qa[a], pq3 = pi_q3[a];
        const float* br = b62 + a * 20;
        const float* mr = m3di + a * 20;
        for (int b = 0; b < 20; ++b) {
            ea += pqa * pi_ta[b] * (double)br[b];
            e3 += pq3 * pi_t3[b] * ((double)mr[b] - bias_shift);
        }
    }
    if (om * ea + al * e3 >= -1e-6) return 0.05;
    double lo = 0.02, hi = 3.0;
    for (int it = 0; it < 36; ++it) {
        double mid = 0.5 * (lo + hi);
        double ma = 0.0, m3 = 0.0;
        for (int a = 0; a < 20; ++a) {
            double pqa = pi_qa[a], pq3 = pi_q3[a];
            const float* br = b62 + a * 20;
            const float* mr = m3di + a * 20;
            for (int b = 0; b < 20; ++b) {
                ma += pqa * pi_ta[b] * std::exp(mid * om * (double)br[b]);
                m3 += pq3 * pi_t3[b] * std::exp(mid * al * ((double)mr[b] - bias_shift));
            }
        }
        if (ma * m3 > 1.0) hi = mid; else lo = mid;
    }
    return 0.5 * (lo + hi);
}

void solve_joint_product_mgf_ya_cpp(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat, const uint8_t* t_bias_flat,
    const float* b62, const float* m3di, const double* aa_bg_f64, const double* bg3_f64,
    int32_t is_protein, float* out
) {
    if (P <= 0) return;
    const bool has_tb = (t_bias_flat != nullptr);
    constexpr int N_G = 59; // al in [0.00, 0.58] step 0.01
    double lam_bg_lut[N_G], exp_a_lut[N_G][400], exp3_lut[N_G][400];
    for (int gi = 0; gi < N_G; ++gi) {
        double al_g = 0.01 * gi;
        double lb = _prod_mgf_root_cpp(aa_bg_f64, aa_bg_f64, b62, bg3_f64, bg3_f64, m3di, 0.0, al_g);
        lam_bg_lut[gi] = lb;
        double om = 1.0 - al_g;
        for (int a = 0; a < 20; ++a) {
            for (int b = 0; b < 20; ++b) {
                double va = lb * om * (double)b62[a * 20 + b];
                if (va > 25.0) va = 25.0;
                exp_a_lut[gi][a * 20 + b] = std::exp(va);
                double v3 = lb * al_g * (double)m3di[a * 20 + b];
                if (v3 > 25.0) v3 = 25.0;
                exp3_lut[gi][a * 20 + b] = std::exp(v3);
            }
        }
    }

    // Precompute unique-target shrunk AA (u_pta) & 3Di (u_pt3) compositions and mean bias ONCE per target!
    std::vector<int32_t> uniq_t(pair_t_idx, pair_t_idx + P);
    std::sort(uniq_t.begin(), uniq_t.end());
    uniq_t.erase(std::unique(uniq_t.begin(), uniq_t.end()), uniq_t.end());
    int32_t Ut = (int32_t)uniq_t.size();
    std::vector<double> u_pta((size_t)Ut * 20, 0.0);
    std::vector<double> u_pt3((size_t)Ut * 20, 0.0);
    std::vector<double> u_tbm(Ut, 0.0);
    std::vector<double> u_tn(Ut, 0.0);

    _parallax_parallel_chunks(Ut, 64, [&](auto&& _next) {
    int32_t _b0, _b1;
    while (_next(_b0, _b1))
    for (int32_t ui = _b0; ui < _b1; ++ui) {
        int32_t ti = uniq_t[ui];
        int64_t ts = t_offsets[ti], te = t_offsets[ti + 1];
        double ta_cnt[20] = {0.0}, t3_cnt[20] = {0.0}, t_n = 0.0, t3_n = 0.0, tb_sum = 0.0;
        for (int64_t j = ts; j < te; ++j) {
            int tai = t_aa_flat[j];
            if (tai < 20) {
                ta_cnt[tai] += 1.0;
                int t3i = (int)(t_3di_flat[j] & 0x1F);
                if (t3i < 20) { t3_cnt[t3i] += 1.0; t3_n += 1.0; }
                t_n += 1.0;
                if (has_tb) tb_sum += (double)t_bias_flat[j] * 0.02;
            }
        }
        u_tn[ui] = t_n;
        if (t_n <= 0.0) continue;
        double sq_t = std::sqrt(t_n), bt = sq_t / (t_n + sq_t), ombt = 1.0 - bt;
        double sq_t3 = std::sqrt(std::max(1.0, t3_n)), bt3 = (t3_n > 0.0) ? (sq_t3 / (t3_n + sq_t3)) : 1.0, ombt3 = 1.0 - bt3;
        double* da = u_pta.data() + (size_t)ui * 20;
        double* d3 = u_pt3.data() + (size_t)ui * 20;
        for (int a = 0; a < 20; ++a) {
            da[a] = ombt * (ta_cnt[a] / t_n) + bt * aa_bg_f64[a];
            d3[a] = (t3_n > 0.0) ? (ombt3 * (t3_cnt[a] / t3_n) + bt3 * bg3_f64[a]) : bg3_f64[a];
        }
        u_tbm[ui] = has_tb ? (tb_sum / t_n) : 0.0;
    }
    });

    // Precompute unique-query-window shrunk AA (u_pqa) & 3Di (u_pq3), al_mean, qb_mean ONCE per window!
    struct QWinKey {
        int32_t si, off, len;
        bool operator<(const QWinKey& o) const {
            if (si != o.si) return si < o.si;
            if (off != o.off) return off < o.off;
            return len < o.len;
        }
        bool operator==(const QWinKey& o) const { return si == o.si && off == o.off && len == o.len; }
    };
    std::vector<QWinKey> uniq_q(P);
    for (int32_t k = 0; k < P; ++k) uniq_q[k] = {pair_q_idx[k], pair_q_off[k], pair_q_len[k]};
    std::sort(uniq_q.begin(), uniq_q.end());
    uniq_q.erase(std::unique(uniq_q.begin(), uniq_q.end()), uniq_q.end());
    int32_t Uq = (int32_t)uniq_q.size();
    std::vector<double> u_pqa((size_t)Uq * 20, 0.0);
    std::vector<double> u_pq3((size_t)Uq * 20, 0.0);
    std::vector<double> u_alm(Uq, 0.0), u_qbm(Uq, 0.0), u_qn(Uq, 0.0);

    _parallax_parallel_chunks(Uq, 64, [&](auto&& _next) {
    int32_t _b0, _b1;
    while (_next(_b0, _b1))
    for (int32_t ui = _b0; ui < _b1; ++ui) {
        int32_t si = uniq_q[ui].si, Lq = uniq_q[ui].len;
        if (Lq <= 0) continue;
        int64_t qs = q_offsets[si] + uniq_q[ui].off;
        const int32_t step_p = is_protein ? 1 : 3;
        int best_ph = 0;
        if (!is_protein) {
            double best_al = -1.0;
            for (int ph = 0; ph < 3; ++ph) {
                double s_al = 0.0;
                for (int32_t pos = ph; pos < Lq; pos += 3) {
                    if (q_aa_flat[qs + pos] < 20) s_al += (double)q_alpha_flat[qs + pos];
                }
                if (s_al > best_al) { best_al = s_al; best_ph = ph; }
            }
        }
        double qa_cnt[20] = {0.0}, q3_cnt[20] = {0.0}, q_n = 0.0, q3_n = 0.0, al_sum = 0.0, qb_sum = 0.0;
        for (int32_t pos = best_ph; pos < Lq; pos += step_p) {
            int64_t p = qs + pos;
            int qai = q_aa_flat[p];
            if (qai < 20) {
                qa_cnt[qai] += 1.0;
                int q3i = (int)(q_3di_flat[p] & 0x1F);
                if (q3i < 20) { q3_cnt[q3i] += 1.0; q3_n += 1.0; }
                q_n += 1.0;
                al_sum += (double)q_alpha_flat[p];
                qb_sum += (double)q_bias_flat[p];
            }
        }
        u_qn[ui] = q_n;
        if (q_n <= 0.0) continue;
        double sq_q = std::sqrt(q_n), bq = sq_q / (q_n + sq_q), ombq = 1.0 - bq;
        double sq_3 = std::sqrt(std::max(1.0, q3_n)), b3 = (q3_n > 0.0) ? (sq_3 / (q3_n + sq_3)) : 1.0, omb3 = 1.0 - b3;
        double* da = u_pqa.data() + (size_t)ui * 20;
        double* d3 = u_pq3.data() + (size_t)ui * 20;
        for (int a = 0; a < 20; ++a) {
            da[a] = ombq * (qa_cnt[a] / q_n) + bq * aa_bg_f64[a];
            d3[a] = (q3_n > 0.0) ? (omb3 * (q3_cnt[a] / q3_n) + b3 * bg3_f64[a]) : bg3_f64[a];
        }
        u_alm[ui] = al_sum / q_n;
        u_qbm[ui] = qb_sum / q_n;
    }
    });

    _parallax_parallel_chunks(P, 128, [&](auto&& _next) {
    int32_t _b0, _b1;
    while (_next(_b0, _b1))
    for (int32_t k = _b0; k < _b1; ++k) {
        out[k] = 1.0f;
        QWinKey qk{pair_q_idx[k], pair_q_off[k], pair_q_len[k]};
        int32_t uqi = (int32_t)(std::lower_bound(uniq_q.begin(), uniq_q.end(), qk) - uniq_q.begin());
        int32_t uti = (int32_t)(std::lower_bound(uniq_t.begin(), uniq_t.end(), pair_t_idx[k]) - uniq_t.begin());
        if (u_qn[uqi] <= 0.0 || u_tn[uti] <= 0.0) continue;

        double al_bar = std::min(0.58, std::max(0.0, u_alm[uqi]));
        int gi = (int)std::llround(al_bar * 100.0);
        if (gi < 0) gi = 0;
        if (gi >= N_G) gi = N_G - 1;
        double al_g = 0.01 * gi;
        double lam_bg = lam_bg_lut[gi];
        if (lam_bg <= 1e-6) continue;

        // Exact DP compositional bias subtracted from m3di (no duplicate 0.5 scaling!)
        double b_mean = has_tb ? (0.5 * (u_qbm[uqi] + u_tbm[uti])) : u_qbm[uqi];
        const double* pqa = u_pqa.data() + (size_t)uqi * 20;
        const double* pta = u_pta.data() + (size_t)uti * 20;
        const double* pq3 = u_pq3.data() + (size_t)uqi * 20;
        const double* pt3 = u_pt3.data() + (size_t)uti * 20;
        const double* ea = exp_a_lut[gi];
        const double* e3 = exp3_lut[gi];

        double ma = 0.0, m3 = 0.0;
        for (int a = 0; a < 20; ++a) {
            double pqa_a = pqa[a], pq3_a = pq3[a];
            const double* ear = ea + a * 20;
            const double* e3r = e3 + a * 20;
            for (int b = 0; b < 20; ++b) {
                ma += pqa_a * pta[b] * ear[b];
                m3 += pq3_a * pt3[b] * e3r[b];
            }
        }
        double mgf_at_bg = ma * m3 * std::exp(-lam_bg * al_g * b_mean);
        if (mgf_at_bg <= 1.0) continue;

        double lam_qt = _prod_mgf_root_cpp(pqa, pta, b62, pq3, pt3, m3di, b_mean, al_g);
        double ratio = lam_qt / std::max(0.05, lam_bg);
        if (ratio < 0.30) ratio = 0.30;
        if (ratio > 1.0) ratio = 1.0;
        out[k] = (float)ratio;
    }
    });
}


// =============================================================================
// P3-TOK V2 ZERO-LUT INT8/__DP4A-MATCHED OPENMP KERNELS (ABI 19)
// =============================================================================

void compute_tok_self_bias_i8_w_cpp(
    int64_t N_seq,
    const int64_t* offsets,
    const uint8_t* aa_flat,
    const int8_t* z_q_i8,          // (tot_pos, 64) int8 (or nullptr if using pq4_u32)
    const uint32_t* pq4_u32,       // (tot_pos,) uint32 (or nullptr if using z_q_i8)
    const int8_t* cb_i8,           // (4, 256, 16) int8
    float kappa_over_denom,        // kappa_star / (127.0 * cb_i8_scale) or kappa_star / (cb_i8_scale^2)
    int32_t half_w,                // 23 (derived from MAT3DI_NATS KA equilibrium)
    int32_t stride,                // 1 for protein, 3 for 3-frame DNA
    uint8_t* out_bias_u8           // quantized at 0.05 nat/step (up to 12.75 nats, symmetric Q <-> T!)
) {
    const int step = (stride == 1) ? 1 : 3;
    const int n_ph = (step == 1) ? 1 : 3;
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        std::vector<int8_t> z_buf;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 32)
#endif
        for (int64_t si = 0; si < N_seq; ++si) {
            const int64_t s0 = offsets[si];
            const int64_t s1 = offsets[si + 1];
            const int64_t L = s1 - s0;
            for (int64_t p = s0; p < s1; ++p) out_bias_u8[p] = 0;
            if (L < 2 * step) continue;
            for (int ph = 0; ph < n_ph; ++ph) {
                const int64_t nf = (step == 1) ? L : ((L - ph + 2) / 3);
                if (nf < 2) continue;
                const int8_t* z_src = nullptr;
                int64_t z_step = 64;
                if (z_q_i8 != nullptr && step == 1) {
                    z_src = z_q_i8 + s0 * 64;
                } else {
                    if ((int64_t)z_buf.size() < nf * 64) z_buf.resize((size_t)(nf * 64));
                    for (int64_t idx = 0; idx < nf; ++idx) {
                        const int64_t p = s0 + ((step == 1) ? idx : (ph + 3 * idx));
                        int8_t* dst = z_buf.data() + idx * 64;
                        if (aa_flat[p] >= 20) {
                            std::memset(dst, 0, 64);
                        } else if (z_q_i8 != nullptr) {
                            std::memcpy(dst, z_q_i8 + p * 64, 64);
                        } else {
                            const uint32_t pk = pq4_u32[p];
                            std::memcpy(dst +  0, cb_i8 + (0 * 256 + (pk & 255u)) * 16, 16);
                            std::memcpy(dst + 16, cb_i8 + (1 * 256 + ((pk >> 8) & 255u)) * 16, 16);
                            std::memcpy(dst + 32, cb_i8 + (2 * 256 + ((pk >> 16) & 255u)) * 16, 16);
                            std::memcpy(dst + 48, cb_i8 + (3 * 256 + ((pk >> 24) & 255u)) * 16, 16);
                        }
                    }
                    z_src = z_buf.data();
                }
                for (int64_t idx = 0; idx < nf; ++idx) {
                    const int64_t pi = s0 + ((step == 1) ? idx : (ph + 3 * idx));
                    if (aa_flat[pi] >= 20) continue;
                    const int64_t lo = std::max<int64_t>(0, idx - half_w);
                    const int64_t hi = std::min<int64_t>(nf, idx + half_w + 1);
                    const int8_t* zi = z_src + idx * z_step;
                    int64_t sum_dot = 0;
                    int cnt = 0;
                    for (int64_t k = lo; k < hi; ++k) {
                        if (k == idx) continue;
                        const int64_t pk_pos = s0 + ((step == 1) ? k : (ph + 3 * k));
                        if (aa_flat[pk_pos] >= 20) continue;
                        const int8_t* zk = z_src + k * z_step;
                        int32_t d = 0;
                        for (int c = 0; c < 64; ++c) d += (int32_t)zi[c] * (int32_t)zk[c];
                        sum_dot += d;
                        ++cnt;
                    }
                    if (cnt > 0) {
                        const float shrink = (float)cnt / ((float)cnt + 1.0f);
                        const float mean_s = ((float)sum_dot / (float)cnt) * kappa_over_denom;
                        const float b_f = (mean_s > 0.0f) ? (shrink * mean_s) : 0.0f;
                        const int qv = (int)std::lrint(b_f * 20.0f);
                        out_bias_u8[pi] = (uint8_t)std::max(0, std::min(255, qv));
                    }
                }
            }
        }
    }
}

void fsw3_tok_v2_dual_score_batch_cpp(
    int32_t P,
    const int32_t* pair_q, const int32_t* pair_t,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int8_t* q_3di_prof_flat,
    const int8_t* q_z_i8, const uint8_t* q_phi_u8, const uint8_t* q_tok_bias_u8,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat,
    const uint16_t* t_rvq_flat, const uint8_t* t_bias_flat,
    const uint8_t* t_p3_vq, const uint32_t* t_tok_pq4, const uint8_t* t_tok_bias_u8,
    const float* rvq_cb_T, const float* b62_T,
    const int8_t* cb_i8, const float* c256_f32, const float* exp_prof_lut, const float* phi_t_lut8,
    float go_e, float ge_e, float fs_e, float stop_pen,
    float go_j, float ge_j, float fs_j,
    float w_tok, float kappa_over_denom, float psi_tok,
    int32_t reverse_target, int32_t compute_jnt, int32_t q_stride,
    float* out_e, float* out_j,
    const int8_t* q_dm_i8, const int8_t* q_dp_i8
) {
    const int32_t qs_step = (q_stride == 1) ? 1 : 3;
    const bool has_tb = (t_bias_flat != nullptr);
    const bool sym_evo = (q_dm_i8 != nullptr && q_dp_i8 != nullptr);
    const _TokV2TbCtx tctx_base{
        q_z_i8, q_phi_u8, q_tok_bias_u8,
        t_p3_vq, t_tok_pq4, t_tok_bias_u8,
        cb_i8, c256_f32, exp_prof_lut, phi_t_lut8,
        w_tok, kappa_over_denom, psi_tok, 0, q_dm_i8, q_dp_i8
    };
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        std::vector<float> buf, dm_t_20;
        std::vector<int8_t> dm_t_i8;
        int32_t cached_ti = -1;
        float row_p3[256];
        int32_t row_dot[1024];
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 16)
#endif
        for (int32_t p = 0; p < P; ++p) {
            const int32_t qi = pair_q[p], ti = pair_t[p];
            const int64_t qs = q_offsets[qi] + pair_q_off[p];
            const int32_t Lq = pair_q_len[p];
            const int64_t ts = t_offsets[ti];
            const int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
            if (Lq < qs_step || Lt <= 0) {
                out_e[p] = 0.0f;
                if (compute_jnt) out_j[p] = 0.0f;
                continue;
            }
            if (sym_evo && ti != cached_ti) {
                _precompute_target_sym_evo_cols(Lt, ts, reverse_target != 0, t_aa_flat, t_3di_flat, t_rvq_flat, rvq_cb_T, dm_t_20, dm_t_i8);
                cached_ti = ti;
            }
            const size_t st = (size_t)Lt + 1;
            if (qs_step == 1) {
                if (buf.size() < 4 * st) buf.resize(4 * st);
                float* He = buf.data();
                float* Fe = He + st;
                float* Hj = Fe + st;
                float* Fj = Hj + st;
                std::fill(He, He + st, 0.0f);
                std::fill(Fe, Fe + st, -1e9f);
                if (compute_jnt) {
                    std::fill(Hj, Hj + st, 0.0f);
                    std::fill(Fj, Fj + st, -1e9f);
                }
                float best_e = 0.0f, best_j = 0.0f;
                for (int32_t i = 0; i < Lq; ++i) {
                    const int64_t qp = qs + i;
                    const uint8_t qa = q_aa_flat[qp];
                    const float qal = compute_jnt ? q_alpha_flat[qp] : 0.0f;
                    const float qbi = compute_jnt ? q_bias_flat[qp] : 0.0f;
                    const float* rr = (qa < 20) ? (rvq_cb_T + qa * 64) : nullptr;
                    const float* br = (qa < 20) ? (b62_T + qa * 20) : nullptr;
                    const int8_t* pr = (compute_jnt && qa < 20 && qal > 0.0f && q_3di_prof_flat != nullptr) ? (q_3di_prof_flat + qp * 20) : nullptr;
                    float qphi_f = 0.0f; int qtb_i = 0;
                    if (compute_jnt && qa < 20 && qal > 0.0f) {
                        _tok_v2_prepare_row(&tctx_base, qp, pr, row_p3, row_dot, qphi_f, qtb_i);
                    }
                    float prev_he = 0.0f, ee = -1e9f;
                    float prev_hj = 0.0f, ej = -1e9f;
                    for (int32_t j = 1; j <= Lt; ++j) {
                        const int64_t tp = reverse_target ? (ts + Lt - j) : (ts + j - 1);
                        const uint8_t ta = t_aa_flat[tp];
                        float se_v, sj_v;
                        if (qa == 20 || ta == 20) { se_v = sj_v = stop_pen; }
                        else if (qa >= 20 || ta >= 20) { se_v = sj_v = -0.25f; }
                        else {
                            const uint16_t rc = t_rvq_flat[tp];
                            const uint8_t t3_raw = t_3di_flat[tp];
                            const uint8_t c_code = (t3_raw >> 5) & 7;
                            if (sym_evo) {
                                se_v = _eval_sym_evo_precomp(
                                    br[ta], dm_t_20[(size_t)(j - 1) * 20 + qa], ta,
                                    q_dm_i8 + qp * 20, q_dp_i8 + qp * 20, dm_t_i8.data() + (size_t)(j - 1) * 20
                                );
                            } else {
                                se_v = br[ta] + g_cpu_rvq_conf[c_code] * (rr[rc & 15] + rr[16 + ((rc >> 4) & 15)] + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)]);
                            }
                            if (compute_jnt && qal > 0.0f) {
                                const float al_eff = std::min(1.0f, qal * TCONF_SQRT_LUT[c_code]);
                                const float b_val = has_tb ? (0.5f * (qbi + (float)t_bias_flat[tp] * 0.02f)) : qbi;
                                const float s3_net = row_p3[t_p3_vq[tp]] - b_val;
                                const float w_eff = w_tok * qphi_f * phi_t_lut8[c_code];
                                float s_str = s3_net;
                                if (w_eff > 0.0f) {
                                    const uint32_t pk = t_tok_pq4[tp];
                                    const int32_t d_i32 = row_dot[pk & 255u] + row_dot[256 + ((pk >> 8) & 255u)]
                                                        + row_dot[512 + ((pk >> 16) & 255u)] + row_dot[768 + ((pk >> 24) & 255u)];
                                    const float ell = (float)d_i32 * kappa_over_denom - psi_tok;
                                    const float b_tok = 0.025f * (float)(qtb_i + (int)t_tok_bias_u8[tp]);
                                    s_str = (1.0f - w_eff) * s3_net + w_eff * (ell - b_tok);
                                }
                                sj_v = (1.0f - al_eff) * se_v + al_eff * s_str;
                            } else {
                                sj_v = se_v;
                            }
                        }
                        const float me = prev_he + se_v;
                        ee = std::max(He[j - 1] - go_e, ee - ge_e);
                        Fe[j] = std::max(He[j] - go_e, Fe[j] - ge_e);
                        prev_he = He[j];
                        const float cur_e = std::max(0.0f, std::max(me, std::max(ee, Fe[j])));
                        He[j] = cur_e;
                        if (cur_e > best_e) best_e = cur_e;

                        if (compute_jnt) {
                            const float mj = prev_hj + sj_v;
                            ej = std::max(Hj[j - 1] - go_j, ej - ge_j);
                            Fj[j] = std::max(Hj[j] - go_j, Fj[j] - ge_j);
                            prev_hj = Hj[j];
                            const float cur_j = std::max(0.0f, std::max(mj, std::max(ej, Fj[j])));
                            Hj[j] = cur_j;
                            if (cur_j > best_j) best_j = cur_j;
                        }
                    }
                }
                out_e[p] = best_e;
                if (compute_jnt) out_j[p] = best_j;
            } else {
                if (buf.size() < 32 * st) buf.resize(32 * st);
                float* He = buf.data();
                float* Ie = He + 8 * st;
                float* Hj = Ie + 8 * st;
                float* Ij = Hj + 8 * st;
                std::fill(He, He + 8 * st, 0.0f);
                std::fill(Ie, Ie + 8 * st, -1e9f);
                if (compute_jnt) {
                    std::fill(Hj, Hj + 8 * st, 0.0f);
                    std::fill(Ij, Ij + 8 * st, -1e9f);
                }
                float best_e = 0.0f, best_j = 0.0f;
                for (int32_t i = 0; i < Lq; ++i) {
                    const int cur = i & 7, im2 = (i - 2) & 7, im3 = (i - 3) & 7, im4 = (i - 4) & 7;
                    const bool hm2 = (i >= 2), hm3 = (i >= 3), hm4 = (i >= 4);
                    float* He_c = He + cur * st; float* Ie_c = Ie + cur * st;
                    const float* He_2 = He + im2 * st; const float* He_3 = He + im3 * st; const float* He_4 = He + im4 * st;
                    const float* Ie_3 = Ie + im3 * st;
                    He_c[0] = 0.0f; Ie_c[0] = -1e9f;

                    float* Hj_c = Hj + cur * st; float* Ij_c = Ij + cur * st;
                    const float* Hj_2 = Hj + im2 * st; const float* Hj_3 = Hj + im3 * st; const float* Hj_4 = Hj + im4 * st;
                    const float* Ij_3 = Ij + im3 * st;
                    if (compute_jnt) { Hj_c[0] = 0.0f; Ij_c[0] = -1e9f; }

                    const int64_t qp = qs + i;
                    const uint8_t qa = q_aa_flat[qp];
                    const float qal = compute_jnt ? q_alpha_flat[qp] : 0.0f;
                    const float qbi = compute_jnt ? q_bias_flat[qp] : 0.0f;
                    const float* rr = (qa < 20) ? (rvq_cb_T + qa * 64) : nullptr;
                    const float* br = (qa < 20) ? (b62_T + qa * 20) : nullptr;
                    const int8_t* pr = (compute_jnt && qa < 20 && qal > 0.0f && q_3di_prof_flat != nullptr) ? (q_3di_prof_flat + qp * 20) : nullptr;
                    float qphi_f = 0.0f; int qtb_i = 0;
                    if (compute_jnt && qa < 20 && qal > 0.0f) {
                        _tok_v2_prepare_row(&tctx_base, qp, pr, row_p3, row_dot, qphi_f, qtb_i);
                    }
                    float Ee = -1e9f, Ej = -1e9f;
                    for (int32_t j = 1; j <= Lt; ++j) {
                        const int32_t jm1 = j - 1;
                        const int64_t tp = reverse_target ? (ts + Lt - j) : (ts + jm1);
                        const uint8_t ta = t_aa_flat[tp];
                        float se_v, sj_v;
                        if (qa == 20 || ta == 20) { se_v = sj_v = stop_pen; }
                        else if (qa >= 20 || ta >= 20) { se_v = sj_v = -0.25f; }
                        else {
                            const uint16_t rc = t_rvq_flat[tp];
                            const uint8_t t3_raw = t_3di_flat[tp];
                            const uint8_t c_code = (t3_raw >> 5) & 7;
                            if (sym_evo) {
                                se_v = _eval_sym_evo_precomp(
                                    br[ta], dm_t_20[(size_t)(j - 1) * 20 + qa], ta,
                                    q_dm_i8 + qp * 20, q_dp_i8 + qp * 20, dm_t_i8.data() + (size_t)(j - 1) * 20
                                );
                            } else {
                                se_v = br[ta] + g_cpu_rvq_conf[c_code] * (rr[rc & 15] + rr[16 + ((rc >> 4) & 15)] + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)]);
                            }
                            if (compute_jnt && qal > 0.0f) {
                                const float al_eff = std::min(1.0f, qal * TCONF_SQRT_LUT[c_code]);
                                const float b_val = has_tb ? (0.5f * (qbi + (float)t_bias_flat[tp] * 0.02f)) : qbi;
                                const float s3_net = row_p3[t_p3_vq[tp]] - b_val;
                                const float w_eff = w_tok * qphi_f * phi_t_lut8[c_code];
                                float s_str = s3_net;
                                if (w_eff > 0.0f) {
                                    const uint32_t pk = t_tok_pq4[tp];
                                    const int32_t d_i32 = row_dot[pk & 255u] + row_dot[256 + ((pk >> 8) & 255u)]
                                                        + row_dot[512 + ((pk >> 16) & 255u)] + row_dot[768 + ((pk >> 24) & 255u)];
                                    const float ell = (float)d_i32 * kappa_over_denom - psi_tok;
                                    const float b_tok = 0.025f * (float)(qtb_i + (int)t_tok_bias_u8[tp]);
                                    s_str = (1.0f - w_eff) * s3_net + w_eff * (ell - b_tok);
                                }
                                sj_v = (1.0f - al_eff) * se_v + al_eff * s_str;
                            } else {
                                sj_v = se_v;
                            }
                        }
                        float pme = 0.0f;
                        if (hm3 && He_3[jm1] > pme) pme = He_3[jm1];
                        if (hm2 && He_2[jm1] - fs_e > pme) pme = He_2[jm1] - fs_e;
                        if (hm4 && He_4[jm1] - fs_e > pme) pme = He_4[jm1] - fs_e;
                        Ee = std::max(He_c[jm1] - go_e, Ee - ge_e);
                        const float ie_v = hm3 ? std::max(He_3[j] - go_e, Ie_3[j] - ge_e) : -1e9f;
                        Ie_c[j] = ie_v;
                        const float he_v = std::max(0.0f, std::max(pme + se_v, std::max(Ee, ie_v)));
                        He_c[j] = he_v;
                        if (he_v > best_e) best_e = he_v;

                        if (compute_jnt) {
                            float pmj = 0.0f;
                            if (hm3 && Hj_3[jm1] > pmj) pmj = Hj_3[jm1];
                            if (hm2 && Hj_2[jm1] - fs_j > pmj) pmj = Hj_2[jm1] - fs_j;
                            if (hm4 && Hj_4[jm1] - fs_j > pmj) pmj = Hj_4[jm1] - fs_j;
                            Ej = std::max(Hj_c[jm1] - go_j, Ej - ge_j);
                            const float ij_v = hm3 ? std::max(Hj_3[j] - go_j, Ij_3[j] - ge_j) : -1e9f;
                            Ij_c[j] = ij_v;
                            const float hj_v = std::max(0.0f, std::max(pmj + sj_v, std::max(Ej, ij_v)));
                            Hj_c[j] = hj_v;
                            if (hj_v > best_j) best_j = hj_v;
                        }
                    }
                }
                out_e[p] = best_e;
                if (compute_jnt) out_j[p] = best_j;
            }
        }
    }
}

void fsw3_tok_v2_traceback_batch_cpp(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int8_t* q_3di_prof_flat,
    const int8_t* q_z_i8, const uint8_t* q_phi_u8, const uint8_t* q_tok_bias_u8,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat,
    const uint16_t* t_rvq_flat, const uint8_t* t_bias_flat,
    const uint8_t* t_p3_vq, const uint32_t* t_tok_pq4, const uint8_t* t_tok_bias_u8,
    const float* rvq_cb_T, const float* b62_T, const float* m3di,
    const int8_t* cb_i8, const float* c256_f32, const float* exp_prof_lut, const float* phi_t_lut8,
    float go, float ge, float fs, float stop_pen,
    float w_tok, float kappa_over_denom, float psi_tok,
    int32_t q_stride, int32_t* out_tb,
    const int8_t* q_dm_i8, const int8_t* q_dp_i8
) {
    if (P <= 0) return;
    const bool has_tb = (t_bias_flat != nullptr);
    const int32_t qs_step = (q_stride == 1) ? 1 : 3;
    constexpr int32_t TB_STRIP = 128;
    constexpr int32_t TB_SUPER = 4096;
    constexpr int32_t TB_SINGLE = (TB_SUPER / TB_STRIP) * 16 * (int32_t)sizeof(float);

    _parallax_parallel_chunks(P, 16, [&](auto&& _next) {
        std::vector<float> ring_state, outer_ckpt, inner_ckpt;
        std::vector<uint8_t> bt_strip;

        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t k = _b0; k < _b1; ++k) {
            int32_t* row = out_tb + (int64_t)k * 9;
            for (int z = 0; z < 9; ++z) row[z] = 0;

            int32_t qi = pair_q_idx[k], ti = pair_t_idx[k];
            int64_t qs = q_offsets[qi] + pair_q_off[k];
            int32_t Lq = pair_q_len[k];
            int64_t ts = t_offsets[ti];
            int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
            if (Lq < qs_step || Lt < 1) continue;

            const size_t stride = (size_t)(Lt + 1);
            const size_t ring_floats = 16 * stride;
            if (ring_state.size() < ring_floats) ring_state.resize(ring_floats);
            std::fill(ring_state.begin(), ring_state.begin() + 8 * stride, 0.0f);
            std::fill(ring_state.begin() + 8 * stride, ring_state.begin() + ring_floats, -1e9f);

            const uint8_t* q_aa = q_aa_flat + qs; const uint8_t* q_3d = q_3di_flat + qs;
            const float* q_al = q_alpha_flat + qs; const float* q_bi = q_bias_flat + qs;
            const uint8_t* t_aa = t_aa_flat + ts; const uint8_t* t_3d = t_3di_flat + ts;
            const uint16_t* t_rvq = t_rvq_flat + ts;
            const uint8_t* t_bi = has_tb ? (t_bias_flat + ts) : nullptr;
            const _TokV2TbCtx tctx{
                q_z_i8, q_phi_u8, q_tok_bias_u8,
                t_p3_vq, t_tok_pq4, t_tok_bias_u8,
                cb_i8, c256_f32, exp_prof_lut, phi_t_lut8,
                w_tok, kappa_over_denom, psi_tok, ts, q_dm_i8, q_dp_i8
            };

            const bool single = (Lq <= TB_SINGLE);
            const int32_t strip_rows = single ? Lq : TB_STRIP;
            if (bt_strip.size() < (size_t)strip_rows * stride) bt_strip.resize((size_t)strip_rows * stride);

            float best = 0.0f; int32_t bi = 0, bj = 0;
            if (single) {
                _fsw3_tb_forward_range(
                    0, Lq, Lt, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi, t_aa, t_3d, t_rvq, t_bi, has_tb,
                    rvq_cb_T, b62_T, m3di, go, ge, fs, stop_pen, q_3di_prof_flat,
                    ring_state.data(), bt_strip.data(), 0, nullptr, &best, &bi, &bj, &tctx
                );
            } else {
                const size_t n_outer = (size_t)((Lq + TB_SUPER - 1) / TB_SUPER);
                if (outer_ckpt.size() < n_outer * ring_floats) outer_ckpt.resize(n_outer * ring_floats);
                _fsw3_tb_forward_range(
                    0, Lq, Lt, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi, t_aa, t_3d, t_rvq, t_bi, has_tb,
                    rvq_cb_T, b62_T, m3di, go, ge, fs, stop_pen, q_3di_prof_flat,
                    ring_state.data(), nullptr, TB_SUPER, outer_ckpt.data(), &best, &bi, &bj, &tctx
                );
            }

            if (best <= 0.0f || bj == 0) {
                if ((outer_ckpt.capacity() + inner_ckpt.capacity()) * sizeof(float) > (4ULL << 20)) {
                    std::vector<float>().swap(outer_ckpt);
                    std::vector<float>().swap(inner_ckpt);
                    std::vector<uint8_t>().swap(bt_strip);
                }
                continue;
            }

            int32_t loaded_super = single ? 0 : -1;
            int32_t loaded_strip = single ? 0 : -1;
            int32_t strip_i0 = 0;

            int32_t ci = bi, cj = bj, q_end = bi, t_end = bj - 1, q_start = bi, t_start = bj - 1;
            int32_t alen = 0, n_id = 0, n_mm = 0, n_go = 0, n_fs = 0, state = 0;
            while (ci >= 0 && cj >= 1) {
                if (!single) {
                    int32_t sup = ci / TB_SUPER;
                    int32_t stp = (ci - sup * TB_SUPER) / TB_STRIP;
                    if (sup != loaded_super) {
                        int32_t sup_i0 = sup * TB_SUPER;
                        int32_t sup_i1 = std::min(bi + 1, sup_i0 + TB_SUPER);
                        size_t n_in = (size_t)((sup_i1 - sup_i0 + TB_STRIP - 1) / TB_STRIP);
                        if (inner_ckpt.size() < n_in * ring_floats) inner_ckpt.resize(n_in * ring_floats);
                        std::memcpy(ring_state.data(), outer_ckpt.data() + (size_t)sup * ring_floats, ring_floats * sizeof(float));
                        _fsw3_tb_forward_range(
                            sup_i0, sup_i1, cj, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi, t_aa, t_3d, t_rvq, t_bi, has_tb,
                            rvq_cb_T, b62_T, m3di, go, ge, fs, stop_pen, q_3di_prof_flat,
                            ring_state.data(), nullptr, TB_STRIP, inner_ckpt.data(), nullptr, nullptr, nullptr, &tctx
                        );
                        loaded_super = sup;
                        loaded_strip = -1;
                    }
                    if (stp != loaded_strip) {
                        strip_i0 = sup * TB_SUPER + stp * TB_STRIP;
                        int32_t strip_i1 = std::min(bi + 1, strip_i0 + TB_STRIP);
                        std::memcpy(ring_state.data(), inner_ckpt.data() + (size_t)stp * ring_floats, ring_floats * sizeof(float));
                        _fsw3_tb_forward_range(
                            strip_i0, strip_i1, cj, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi, t_aa, t_3d, t_rvq, t_bi, has_tb,
                            rvq_cb_T, b62_T, m3di, go, ge, fs, stop_pen, q_3di_prof_flat,
                            ring_state.data(), bt_strip.data(), 0, nullptr, nullptr, nullptr, nullptr, &tctx
                        );
                        loaded_strip = stp;
                    }
                }
                uint8_t packed = bt_strip[(size_t)(ci - strip_i0) * stride + cj];
                if (state == 0) {
                    uint8_t code = packed & 0x07;
                    if (code == 0) break;
                    if (code <= 3) {
                        q_start = ci; t_start = cj - 1; ++alen;
                        if (q_aa[ci] == t_aa[cj - 1] && q_aa[ci] < 20) ++n_id; else ++n_mm;
                        if (code == 2 || code == 3) { ++n_fs; ++n_go; }
                        int32_t step_i = (code == 1) ? qs_step : ((code == 2) ? 2 : 4);
                        if (ci < step_i || cj == 1) break;
                        ci -= step_i; --cj;
                    } else if (code == 4) { ++n_go; state = 4; }
                    else { ++n_go; state = 5; }
                } else if (state == 4) {
                    q_start = ci; t_start = cj - 1; ++alen;
                    bool keep_e = (packed & 0x08) != 0;
                    if (cj <= 1) break;
                    --cj; state = keep_e ? 4 : 0;
                } else {
                    q_start = ci; t_start = cj - 1; ++alen;
                    bool keep_i = (packed & 0x10) != 0;
                    if (ci < qs_step) break;
                    ci -= qs_step; state = keep_i ? 5 : 0;
                }
            }
            row[0] = q_start; row[1] = q_end; row[2] = t_start; row[3] = t_end;
            row[4] = alen; row[5] = n_id; row[6] = n_mm; row[7] = n_go; row[8] = n_fs;

            if ((outer_ckpt.capacity() + inner_ckpt.capacity()) * sizeof(float) > (4ULL << 20)) {
                std::vector<float>().swap(outer_ckpt);
                std::vector<float>().swap(inner_ckpt);
                std::vector<uint8_t>().swap(bt_strip);
            }
        }
    });
}

void fsw3_tok_v2_trace_box_columns_batch_cpp(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int32_t* pair_t_off, const int32_t* pair_t_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int8_t* q_3di_prof_flat,
    const int8_t* q_z_i8, const uint8_t* q_phi_u8, const uint8_t* q_tok_bias_u8,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat,
    const uint16_t* t_rvq_flat, const uint8_t* t_bias_flat,
    const uint8_t* t_p3_vq, const uint32_t* t_tok_pq4, const uint8_t* t_tok_bias_u8,
    const float* rvq_cb_T, const float* b62_T, const float* m3di,
    const int8_t* cb_i8, const float* c256_f32, const float* exp_prof_lut, const float* phi_t_lut8,
    float go, float ge, float fs, float stop_pen,
    float w_tok, float kappa_over_denom, float psi_tok,
    int32_t q_stride,
    const int64_t* col_offsets, int32_t* out_counts, int32_t* out_qpos, int32_t* out_tpos,
    const int8_t* q_dm_i8, const int8_t* q_dp_i8
) {
    const int32_t qs_step = (q_stride == 1) ? 1 : 3;
    const bool has_tb = (t_bias_flat != nullptr);
    static constexpr int32_t TB_STRIP = 128;
    static constexpr int32_t TB_SUPER = 4096;
    static constexpr int32_t TB_SINGLE = 2048;

#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        std::vector<float> ring_buf, l1_ckpts, l2_ckpts;
        std::vector<uint8_t> bt_strip;

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 16)
#endif
        for (int32_t p = 0; p < P; ++p) {
            out_counts[p] = 0;
            const int32_t qi = pair_q_idx[p], ti = pair_t_idx[p];
            const int64_t q_seq_s = q_offsets[qi], q_seq_e = q_offsets[qi + 1];
            const int64_t t_seq_s = t_offsets[ti], t_seq_e = t_offsets[ti + 1];
            const int32_t q_box_o = std::max<int32_t>(0, pair_q_off[p]);
            const int32_t t_box_o = std::max<int32_t>(0, pair_t_off[p]);
            const int64_t qs = q_seq_s + q_box_o;
            const int64_t ts = t_seq_s + t_box_o;
            if (qs >= q_seq_e || ts >= t_seq_e) continue;
            const int32_t Lq = (int32_t)std::min<int64_t>(pair_q_len[p], q_seq_e - qs);
            const int32_t Lt = (int32_t)std::min<int64_t>(pair_t_len[p], t_seq_e - ts);
            const int64_t out_base = col_offsets[p];
            const int32_t cap = (int32_t)(col_offsets[p + 1] - out_base);
            if (Lq < qs_step || Lt <= 0 || cap <= 0) continue;

            const uint8_t* q_aa = q_aa_flat + qs;
            const uint8_t* q_3d = q_3di_flat + qs;
            const float* q_al = q_alpha_flat + qs;
            const float* q_bi = q_bias_flat + qs;
            const uint8_t* t_aa = t_aa_flat + ts;
            const uint8_t* t_3d = t_3di_flat + ts;
            const uint16_t* t_rvq = t_rvq_flat + ts;
            const uint8_t* t_bi = has_tb ? (t_bias_flat + ts) : nullptr;
            const _TokV2TbCtx tctx{
                q_z_i8, q_phi_u8, q_tok_bias_u8,
                t_p3_vq, t_tok_pq4, t_tok_bias_u8,
                cb_i8, c256_f32, exp_prof_lut, phi_t_lut8,
                w_tok, kappa_over_denom, psi_tok, ts, q_dm_i8, q_dp_i8
            };

            const size_t stride = (size_t)Lt + 1;
            const size_t ring_floats = 16 * stride;
            if (ring_buf.size() < ring_floats) ring_buf.resize(ring_floats);
            std::fill(ring_buf.begin(), ring_buf.begin() + 8 * stride, 0.0f);
            std::fill(ring_buf.begin() + 8 * stride, ring_buf.begin() + ring_floats, -1e9f);

            float best = 0.0f;
            int32_t bi = 0, bj = 0;
            int32_t n_written = 0;
            int32_t* o_qp = out_qpos + out_base;
            int32_t* o_tp = out_tpos + out_base;

            if (Lq <= TB_SINGLE) {
                const size_t need_bt = (size_t)Lq * stride;
                if (bt_strip.size() < need_bt) bt_strip.resize(need_bt);
                _fsw3_tb_forward_range(
                    0, Lq, Lt, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi,
                    t_aa, t_3d, t_rvq, t_bi, has_tb, rvq_cb_T, b62_T, m3di,
                    go, ge, fs, stop_pen, q_3di_prof_flat, ring_buf.data(),
                    bt_strip.data(), 0, nullptr, &best, &bi, &bj, &tctx
                );
                if (best <= 0.0f || bj <= 0) continue;

                int32_t ci = bi, cj = bj, state = 0;
                while (ci >= 0 && cj > 0) {
                    const uint8_t raw = bt_strip[(size_t)ci * stride + cj];
                    const uint8_t h_code = raw & 0x07;
                    if (state == 0) {
                        if (h_code == 0) break;
                        state = h_code;
                    }
                    if (state >= 1 && state <= 3) {
                        const int step = (qs_step == 1) ? 1 : ((state == 1) ? 3 : ((state == 2) ? 2 : 4));
                        if (n_written < cap) {
                            o_qp[n_written] = q_box_o + ci;
                            o_tp[n_written] = t_box_o + (cj - 1);
                            ++n_written;
                        }
                        ci -= step; cj -= 1; state = 0;
                    } else if (state == 4) {
                        const bool ext = (raw & 0x08) != 0;
                        cj -= 1;
                        if (!ext) state = 0;
                    } else {
                        const int step = (qs_step == 1) ? 1 : 3;
                        const bool ext = (raw & 0x10) != 0;
                        ci -= step;
                        if (!ext) state = 0;
                    }
                }
            } else {
                const int32_t n_l1 = (Lq + TB_SUPER - 1) / TB_SUPER;
                if (l1_ckpts.size() < (size_t)n_l1 * ring_floats) l1_ckpts.resize((size_t)n_l1 * ring_floats);
                _fsw3_tb_forward_range(
                    0, Lq, Lt, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi,
                    t_aa, t_3d, t_rvq, t_bi, has_tb, rvq_cb_T, b62_T, m3di,
                    go, ge, fs, stop_pen, q_3di_prof_flat, ring_buf.data(),
                    nullptr, TB_SUPER, l1_ckpts.data(), &best, &bi, &bj, &tctx
                );
                if (best <= 0.0f || bj <= 0) continue;

                constexpr int32_t MAX_L2 = TB_SUPER / TB_STRIP;
                if (l2_ckpts.size() < (size_t)MAX_L2 * ring_floats) l2_ckpts.resize((size_t)MAX_L2 * ring_floats);
                if (bt_strip.size() < (size_t)TB_STRIP * stride) bt_strip.resize((size_t)TB_STRIP * stride);

                int32_t cur_s1 = -1, cur_s2 = -1;
                int32_t ci = bi, cj = bj, state = 0;
                while (ci >= 0 && cj > 0) {
                    const int32_t s1 = ci / TB_SUPER;
                    const int32_t s1_begin = s1 * TB_SUPER;
                    const int32_t s1_end = std::min(Lq, s1_begin + TB_SUPER);
                    if (s1 != cur_s1) {
                        std::memcpy(ring_buf.data(), l1_ckpts.data() + (size_t)s1 * ring_floats, ring_floats * sizeof(float));
                        _fsw3_tb_forward_range(
                            s1_begin, s1_end, Lt, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi,
                            t_aa, t_3d, t_rvq, t_bi, has_tb, rvq_cb_T, b62_T, m3di,
                            go, ge, fs, stop_pen, q_3di_prof_flat, ring_buf.data(),
                            nullptr, TB_STRIP, l2_ckpts.data(), nullptr, nullptr, nullptr, &tctx
                        );
                        cur_s1 = s1; cur_s2 = -1;
                    }
                    const int32_t s2 = (ci - s1_begin) / TB_STRIP;
                    const int32_t s2_begin = s1_begin + s2 * TB_STRIP;
                    const int32_t s2_end = std::min(s1_end, s2_begin + TB_STRIP);
                    if (s2 != cur_s2) {
                        std::memcpy(ring_buf.data(), l2_ckpts.data() + (size_t)s2 * ring_floats, ring_floats * sizeof(float));
                        _fsw3_tb_forward_range(
                            s2_begin, s2_end, Lt, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi,
                            t_aa, t_3d, t_rvq, t_bi, has_tb, rvq_cb_T, b62_T, m3di,
                            go, ge, fs, stop_pen, q_3di_prof_flat, ring_buf.data(),
                            bt_strip.data(), 0, nullptr, nullptr, nullptr, nullptr, &tctx
                        );
                        cur_s2 = s2;
                    }
                    const uint8_t raw = bt_strip[(size_t)(ci - s2_begin) * stride + cj];
                    const uint8_t h_code = raw & 0x07;
                    if (state == 0) {
                        if (h_code == 0) break;
                        state = h_code;
                    }
                    if (state >= 1 && state <= 3) {
                        const int step = (qs_step == 1) ? 1 : ((state == 1) ? 3 : ((state == 2) ? 2 : 4));
                        if (n_written < cap) {
                            o_qp[n_written] = q_box_o + ci;
                            o_tp[n_written] = t_box_o + (cj - 1);
                            ++n_written;
                        }
                        ci -= step; cj -= 1; state = 0;
                    } else if (state == 4) {
                        const bool ext = (raw & 0x08) != 0;
                        cj -= 1;
                        if (!ext) state = 0;
                    } else {
                        const int step = (qs_step == 1) ? 1 : 3;
                        const bool ext = (raw & 0x10) != 0;
                        ci -= step;
                        if (!ext) state = 0;
                    }
                }
            }
            for (int32_t a = 0, b = n_written - 1; a < b; ++a, --b) {
                std::swap(o_qp[a], o_qp[b]);
                std::swap(o_tp[a], o_tp[b]);
            }
            out_counts[p] = n_written;
        }
    }
}


void parallax_mol_damp_and_sym_pp_cpp(
    int32_t Ns,
    const int64_t* s_offsets,
    const uint8_t* q_aa_flat,
    const float* q_conf_flat,
    const uint8_t* q_enc_mask,
    const int8_t* q_z_in,
    int8_t* q_z_out,
    float* phi_mol_out,
    const int8_t* q_dm_raw,
    const int8_t* q_dp_raw,
    int8_t* q_dm_out,
    int8_t* q_dp_out,
    const float* wq_lut8,
    float mu_conf_rev,
    float c_cal,
    int32_t half_w_ka,
    int32_t q_stride,
    int32_t do_z_damp,
    int32_t do_sym_pp
) {
    const int32_t step = (q_stride == 1) ? 1 : 3;
    const int32_t hw = std::max<int32_t>(1, half_w_ka);
    const float denom = std::max(0.05f, c_cal - mu_conf_rev);
    const float c_fixed = std::sqrt(0.75f);

    _parallax_parallel_chunks(Ns, 8, [&](auto&& _next) {
        std::vector<int64_t> cs_v;
        std::vector<int64_t> cs_dm, cs_dp;
        std::vector<double> ps_cf;
        int32_t b0, b1;
        while (_next(b0, b1)) {
            for (int32_t si = b0; si < b1; ++si) {
                const int64_t s0 = s_offsets[si], s1 = s_offsets[si + 1];
                if (s1 <= s0) {
                    if (phi_mol_out != nullptr) phi_mol_out[si] = 0.0f;
                    continue;
                }
                // 1. Molecule / reading-frame peak window foldability Phi_mol in [0, 1]
                float phi_m = 1.0f;
                if (do_z_damp) {
                    double mc = 0.0;
                    if (step == 1) {
                        int64_t cnt_v = 0;
                        ps_cf.assign((size_t)(s1 - s0 + 1), 0.0);
                        for (int64_t p = s0; p < s1; ++p) {
                            const double raw_c = (double)q_conf_flat[p];
                            const bool ok = (q_aa_flat[p] < 20) && std::isfinite(raw_c) && (q_enc_mask == nullptr || q_enc_mask[p] > 0);
                            if (ok) {
                                ps_cf[(size_t)(cnt_v + 1)] = ps_cf[(size_t)cnt_v] + raw_c;
                                ++cnt_v;
                            }
                        }
                        if (cnt_v > 0) {
                            mc = ps_cf[(size_t)cnt_v] / (double)cnt_v;
                        }
                    } else {
                        for (int ph = 0; ph < 3; ++ph) {
                            const int64_t m_ph = (s1 > s0 + ph) ? ((s1 - (s0 + ph) + 2) / 3) : 0;
                            if (m_ph <= 0) continue;
                            const int64_t w_eff = std::min<int64_t>(m_ph, hw);
                            int64_t p = s0 + ph;
                            while (p < s1) {
                                while (p < s1 && !((q_aa_flat[p] < 20) && std::isfinite((double)q_conf_flat[p]) && (q_enc_mask == nullptr || q_enc_mask[p] > 0))) p += 3;
                                if (p >= s1) break;
                                int64_t run_n = 0;
                                ps_cf.resize(1);
                                ps_cf[0] = 0.0;
                                while (p < s1 && (q_aa_flat[p] < 20) && std::isfinite((double)q_conf_flat[p]) && (q_enc_mask == nullptr || q_enc_mask[p] > 0)) {
                                    ps_cf.push_back(ps_cf.back() + (double)q_conf_flat[p]);
                                    ++run_n;
                                    p += 3;
                                }
                                if (run_n > 0) {
                                    double mc_r = 0.0;
                                    if (run_n <= hw) {
                                        mc_r = (run_n <= w_eff) ? (ps_cf[(size_t)run_n] / (double)std::max<int64_t>(1, w_eff)) : (ps_cf[(size_t)run_n] / (double)run_n);
                                    } else {
                                        double best_s = 0.0;
                                        for (int64_t k = hw; k <= run_n; ++k) {
                                            const double ws = ps_cf[(size_t)k] - ps_cf[(size_t)(k - hw)];
                                            if (ws > best_s) best_s = ws;
                                        }
                                        mc_r = best_s / (double)hw;
                                    }
                                    if (mc_r > mc) mc = mc_r;
                                }
                            }
                        }
                    }
                    phi_m = (float)std::min(1.0, std::max(0.0, (mc - (double)mu_conf_rev) / (double)denom));
                    if (phi_mol_out != nullptr) phi_mol_out[si] = phi_m;

                    const float s_w = 0.5f * phi_m;
                    for (int64_t p = s0; p < s1; ++p) {
                        const int8_t* zi = q_z_in + p * 64;
                        int8_t* zo = q_z_out + p * 64;
                        float n12_sq = 0.0f, n24_sq = 0.0f;
                        for (int d = 0; d < 16; ++d) { const float v = (float)zi[d]; n12_sq += v * v; }
                        for (int d = 16; d < 64; ++d) { const float v = (float)zi[d]; n24_sq += v * v; }
                        if (n12_sq + n24_sq > 1e-6f) {
                            const float sc12 = (n12_sq > 1e-12f) ? (s_w * 127.0f / std::sqrt(n12_sq)) : 0.0f;
                            const float sc24 = (n24_sq > 1e-12f) ? (c_fixed * 127.0f / std::sqrt(n24_sq)) : 0.0f;
                            for (int d = 0; d < 16; ++d) {
                                const float v = (float)zi[d] * sc12;
                                zo[d] = (int8_t)(int)std::nearbyintf(std::min(127.0f, std::max(-127.0f, std::isfinite(v) ? v : 0.0f)));
                            }
                            for (int d = 16; d < 64; ++d) {
                                const float v = (float)zi[d] * sc24;
                                zo[d] = (int8_t)(int)std::nearbyintf(std::min(127.0f, std::max(-127.0f, std::isfinite(v) ? v : 0.0f)));
                            }
                        } else if (zo != zi) {
                            std::memcpy(zo, zi, 64);
                        }
                    }
                } else if (phi_mol_out != nullptr) {
                    phi_m = phi_mol_out[si];
                }

                // 2. Exact int64-prefix-sum [-hw, +hw] leave-one-out de-drifting + smooth spherical iso-variance fusion
                if (do_sym_pp && q_dm_raw != nullptr && q_dp_raw != nullptr && q_dm_out != nullptr && q_dp_out != nullptr) {
                    const int n_ph = (step == 1) ? 1 : 3;
                    for (int ph = 0; ph < n_ph; ++ph) {
                        const int64_t m = (s1 - (s0 + ph) + step - 1) / step;
                        if (m <= 0) continue;
                        cs_v.assign((size_t)(m + 1), 0);
                        cs_dm.assign((size_t)(m + 1) * 20, 0);
                        cs_dp.assign((size_t)(m + 1) * 20, 0);
                        for (int64_t idx = 0; idx < m; ++idx) {
                            const int64_t p = s0 + ph + idx * step;
                            const bool ok = (q_aa_flat[p] < 20) && (q_enc_mask == nullptr || q_enc_mask[p] > 0);
                            cs_v[(size_t)(idx + 1)] = cs_v[(size_t)idx] + (ok ? 1 : 0);
                            const int8_t* dmr = q_dm_raw + p * 20;
                            const int8_t* dpr = q_dp_raw + p * 20;
                            int64_t* cdm_n = cs_dm.data() + (size_t)(idx + 1) * 20;
                            const int64_t* cdm_p = cs_dm.data() + (size_t)idx * 20;
                            int64_t* cdp_n = cs_dp.data() + (size_t)(idx + 1) * 20;
                            const int64_t* cdp_p = cs_dp.data() + (size_t)idx * 20;
                            for (int x = 0; x < 20; ++x) {
                                cdm_n[x] = cdm_p[x] + (ok ? (int64_t)dmr[x] : 0);
                                cdp_n[x] = cdp_p[x] + (ok ? (int64_t)dpr[x] : 0);
                            }
                        }
                        for (int64_t idx = 0; idx < m; ++idx) {
                            const int64_t p = s0 + ph + idx * step;
                            const uint8_t qa = q_aa_flat[p];
                            int8_t* dmo = q_dm_out + p * 20;
                            int8_t* dpo = q_dp_out + p * 20;
                            const bool ok = (qa < 20) && (q_enc_mask == nullptr || q_enc_mask[p] > 0);
                            if (!ok || !(phi_m > 0.0f)) {
                                std::memset(dmo, 0, 20);
                                std::memset(dpo, 0, 20);
                                continue;
                            }
                            float cf_v = q_conf_flat[p];
                            if (!std::isfinite(cf_v)) cf_v = 0.0f;
                            cf_v = std::min(1.0f, std::max(0.0f, cf_v));
                            const int c_code = 1 + (int)std::nearbyintf(std::min(6.0f, std::max(0.0f, cf_v * 6.0f)));
                            const float alpha_q = phi_m * wq_lut8[c_code];
                            if (!(alpha_q > 0.0f)) {
                                std::memset(dmo, 0, 20);
                                std::memset(dpo, 0, 20);
                                continue;
                            }
                            const float inv_norm = 1.0f / std::sqrt(1.0f + alpha_q * alpha_q);
                            const float cq = alpha_q * inv_norm;
                            const float ct_m1 = inv_norm - 1.0f;

                            const int64_t lo = std::max<int64_t>(0, idx - hw);
                            const int64_t hi = std::min<int64_t>(m, idx + hw + 1);
                            const int64_t cnt = (cs_v[(size_t)hi] - cs_v[(size_t)lo]) - 1;
                            const float shrink = (cnt > 0) ? ((float)cnt / ((float)cnt + 1.0f)) : 0.0f;
                            const float inv_cnt = (cnt > 0) ? (1.0f / (float)cnt) : 0.0f;

                            const int8_t* dmr = q_dm_raw + p * 20;
                            const int8_t* dpr = q_dp_raw + p * 20;
                            const int64_t* cdm_hi = cs_dm.data() + (size_t)hi * 20;
                            const int64_t* cdm_lo = cs_dm.data() + (size_t)lo * 20;
                            const int64_t* cdp_hi = cs_dp.data() + (size_t)hi * 20;
                            const int64_t* cdp_lo = cs_dp.data() + (size_t)lo * 20;
                            for (int x = 0; x < 20; ++x) {
                                const float dm_i = (float)dmr[x];
                                const float dp_i = (float)dpr[x];
                                const float nb_dm = (float)((cdm_hi[x] - cdm_lo[x]) - (int64_t)dmr[x]) * inv_cnt;
                                const float nb_dp = (float)((cdp_hi[x] - cdp_lo[x]) - (int64_t)dpr[x]) * inv_cnt;
                                const float dm_dedrift = dm_i - shrink * std::max(0.0f, nb_dm);
                                const float dp_dedrift = dp_i - shrink * nb_dp;
                                const float dm_sc = cq * dm_dedrift;
                                const float dp_sc = alpha_q * dp_dedrift + ((x == (int)qa) ? (127.0f * ct_m1) : 0.0f);
                                dmo[x] = (int8_t)(int)std::nearbyintf(std::min(127.0f, std::max(-127.0f, dm_sc)));
                                dpo[x] = (int8_t)(int)std::nearbyintf(std::min(127.0f, std::max(-127.0f, dp_sc)));
                            }
                        }
                    }
                }
            }
        }
    });
}

// =============================================================================
// UNIFIED NATIVE ALIGNMENT STRING + WATERMAN-EGGERT MULTI-HSP TRACEBACK
// Uses the EXACT same `_fsw3_tb_forward_range_impl` recurrence and state walk
// as primary traceback (supporting plain 3Di, tok_v2, sym_pp, q_stride=1/3,
// Griewank checkpointing, optional Waterman-Eggert box masks, and exact
// alignment string + step-opcode emission with 100% column-projection parity).
// =============================================================================
void fsw3_trace_alignment_batch_cpp(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int8_t* q_3di_prof_flat,
    const int8_t* q_z_i8, const uint8_t* q_phi_u8, const uint8_t* q_tok_bias_u8,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat,
    const uint16_t* t_rvq_flat, const uint8_t* t_bias_flat,
    const uint8_t* t_p3_vq, const uint32_t* t_tok_pq4, const uint8_t* t_tok_bias_u8,
    const float* rvq_cb_T, const float* b62_T, const float* m3di,
    const int8_t* cb_i8, const float* c256_f32, const float* exp_prof_lut, const float* phi_t_lut8,
    float go, float ge, float fs, float stop_pen,
    float w_tok, float kappa_over_denom, float psi_tok,
    int32_t q_stride,
    const int8_t* q_dm_i8, const int8_t* q_dp_i8,
    const int32_t* mask_offsets,
    const int32_t* mask_q0, const int32_t* mask_q1,
    const int32_t* mask_t0, const int32_t* mask_t1,
    int32_t* out_tb,
    float* out_score,
    float* out_mgf,
    const int64_t* out_aln_offsets,
    int32_t* out_aln_len,
    uint8_t* out_qaln,
    uint8_t* out_taln,
    uint8_t* out_ops
) {
    if (P <= 0) return;
    const bool has_tb = (t_bias_flat != nullptr);
    const bool has_tok_v2 = (
        t_p3_vq != nullptr && q_z_i8 != nullptr && q_phi_u8 != nullptr
        && q_tok_bias_u8 != nullptr && t_tok_pq4 != nullptr && t_tok_bias_u8 != nullptr
        && cb_i8 != nullptr && c256_f32 != nullptr && exp_prof_lut != nullptr && phi_t_lut8 != nullptr
    );
    const bool has_sym_pp = (q_dm_i8 != nullptr && q_dp_i8 != nullptr);
    const int32_t qs_step = (q_stride == 1) ? 1 : 3;
    constexpr int32_t TB_STRIP = 128;
    constexpr int32_t TB_SUPER = 4096;
    constexpr int32_t TB_SINGLE = (TB_SUPER / TB_STRIP) * 16 * (int32_t)sizeof(float);

    _parallax_parallel_chunks(P, 16, [&](auto&& _next) {
        static constexpr uint8_t AA_LUT[22] = {
            'A','C','D','E','F','G','H','I','K','L','M','N','P','Q','R','S','T','V','W','Y','*','X'
        };
        std::vector<float> ring_state, outer_ckpt, inner_ckpt;
        std::vector<uint8_t> bt_strip;
        std::vector<uint8_t> q_rev, t_rev, op_rev;
        std::vector<_HspUStatStep> hsp_steps;

        auto maybe_shrink = [&]() {
            if ((outer_ckpt.capacity() + inner_ckpt.capacity()) * sizeof(float) > (4ULL << 20)
                || bt_strip.capacity() > (8ULL << 20)) {
                std::vector<float>().swap(outer_ckpt);
                std::vector<float>().swap(inner_ckpt);
                std::vector<uint8_t>().swap(bt_strip);
            }
        };

        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t k = _b0; k < _b1; ++k) {
            int32_t* row = out_tb + (int64_t)k * 9;
            for (int z = 0; z < 9; ++z) row[z] = 0;
            if (out_score) out_score[k] = 0.0f;
            if (out_mgf) out_mgf[k] = 1.0f;
            if (out_aln_len) out_aln_len[k] = 0;

            const int32_t qi = pair_q_idx[k], ti = pair_t_idx[k];
            const int64_t qs = q_offsets[qi] + pair_q_off[k];
            const int32_t Lq = pair_q_len[k];
            const int64_t ts = t_offsets[ti];
            const int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
            if (Lq < qs_step || Lt < 1) continue;

            const int32_t m_beg = (mask_offsets != nullptr) ? mask_offsets[k] : 0;
            const int32_t m_end = (mask_offsets != nullptr) ? mask_offsets[k + 1] : 0;
            const int32_t n_m = std::max<int32_t>(0, m_end - m_beg);
            const int32_t* pmq0 = (n_m > 0 && mask_q0) ? (mask_q0 + m_beg) : nullptr;
            const int32_t* pmq1 = (n_m > 0 && mask_q1) ? (mask_q1 + m_beg) : nullptr;
            const int32_t* pmt0 = (n_m > 0 && mask_t0) ? (mask_t0 + m_beg) : nullptr;
            const int32_t* pmt1 = (n_m > 0 && mask_t1) ? (mask_t1 + m_beg) : nullptr;
            const bool use_mask = (n_m > 0 && pmq0 && pmq1 && pmt0 && pmt1);

            _TokV2TbCtx tctx{};
            const _TokV2TbCtx* ctx_ptr = nullptr;
            if (has_tok_v2 || has_sym_pp) {
                tctx.q_z_i8 = has_tok_v2 ? q_z_i8 : nullptr;
                tctx.q_phi_u8 = has_tok_v2 ? q_phi_u8 : nullptr;
                tctx.q_tok_bias_u8 = has_tok_v2 ? q_tok_bias_u8 : nullptr;
                tctx.t_p3_vq = has_tok_v2 ? t_p3_vq : nullptr;
                tctx.t_tok_pq4 = has_tok_v2 ? t_tok_pq4 : nullptr;
                tctx.t_tok_bias_u8 = has_tok_v2 ? t_tok_bias_u8 : nullptr;
                tctx.cb_i8 = has_tok_v2 ? cb_i8 : nullptr;
                tctx.c256_f32 = has_tok_v2 ? c256_f32 : nullptr;
                tctx.exp_prof_lut = has_tok_v2 ? exp_prof_lut : nullptr;
                tctx.phi_t_lut8 = has_tok_v2 ? phi_t_lut8 : nullptr;
                tctx.w_tok = w_tok;
                tctx.kappa_over_denom = kappa_over_denom;
                tctx.psi_tok = psi_tok;
                tctx.ts = ts;
                tctx.q_dm_i8 = has_sym_pp ? q_dm_i8 : nullptr;
                tctx.q_dp_i8 = has_sym_pp ? q_dp_i8 : nullptr;
                ctx_ptr = &tctx;
            }

            const size_t stride = (size_t)(Lt + 1);
            const size_t ring_floats = 16 * stride;
            if (ring_state.size() < ring_floats) ring_state.resize(ring_floats);
            std::fill(ring_state.begin(), ring_state.begin() + 8 * stride, 0.0f);
            std::fill(ring_state.begin() + 8 * stride, ring_state.begin() + ring_floats, -1e9f);

            const uint8_t* q_aa = q_aa_flat + qs; const uint8_t* q_3d = q_3di_flat + qs;
            const float* q_al = q_alpha_flat + qs; const float* q_bi = q_bias_flat + qs;
            const uint8_t* t_aa = t_aa_flat + ts; const uint8_t* t_3d = t_3di_flat + ts;
            const uint16_t* t_rvq = t_rvq_flat + ts;
            const uint8_t* t_bi = has_tb ? (t_bias_flat + ts) : nullptr;

            auto run_fwd = [&](int32_t ib, int32_t ie, int32_t cur_lt, uint8_t* bt_o,
                               int32_t ck_s, float* ck_b, float* b_io, int32_t* bi_o, int32_t* bj_o) {
                if (use_mask) {
                    _fsw3_tb_forward_range_impl<true>(
                        ib, ie, cur_lt, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi,
                        t_aa, t_3d, t_rvq, t_bi, has_tb, rvq_cb_T, b62_T, m3di,
                        go, ge, fs, stop_pen, q_3di_prof_flat, ring_state.data(),
                        bt_o, ck_s, ck_b, b_io, bi_o, bj_o, ctx_ptr,
                        n_m, pmq0, pmq1, pmt0, pmt1
                    );
                } else {
                    _fsw3_tb_forward_range_impl<false>(
                        ib, ie, cur_lt, stride, qs_step, qs, q_aa, q_3d, q_al, q_bi,
                        t_aa, t_3d, t_rvq, t_bi, has_tb, rvq_cb_T, b62_T, m3di,
                        go, ge, fs, stop_pen, q_3di_prof_flat, ring_state.data(),
                        bt_o, ck_s, ck_b, b_io, bi_o, bj_o, ctx_ptr
                    );
                }
            };

            const bool single = (Lq <= TB_SINGLE);
            const int32_t strip_rows = single ? Lq : TB_STRIP;
            if (bt_strip.size() < (size_t)strip_rows * stride) bt_strip.resize((size_t)strip_rows * stride);

            float best = 0.0f; int32_t bi = 0, bj = 0;
            if (single) {
                run_fwd(0, Lq, Lt, bt_strip.data(), 0, nullptr, &best, &bi, &bj);
            } else {
                const size_t n_outer = (size_t)((Lq + TB_SUPER - 1) / TB_SUPER);
                if (outer_ckpt.size() < n_outer * ring_floats) outer_ckpt.resize(n_outer * ring_floats);
                run_fwd(0, Lq, Lt, nullptr, TB_SUPER, outer_ckpt.data(), &best, &bi, &bj);
            }

            if (best <= 0.0f || bj == 0) {
                maybe_shrink();
                continue;
            }
            if (out_score) out_score[k] = best;

            int32_t loaded_super = single ? 0 : -1;
            int32_t loaded_strip = single ? 0 : -1;
            int32_t strip_i0 = 0;

            int32_t ci = bi, cj = bj, q_end = bi, t_end = bj - 1, q_start = bi, t_start = bj - 1;
            int32_t alen = 0, n_id = 0, n_mm = 0, n_go = 0, n_fs = 0, state = 0;
            const bool want_str = (out_aln_offsets != nullptr && out_qaln != nullptr && out_taln != nullptr);
            const bool want_ops = (want_str && out_ops != nullptr);
            const bool want_mgf = (out_mgf != nullptr);
            if (want_str) { q_rev.clear(); t_rev.clear(); if (want_ops) op_rev.clear(); }
            if (want_mgf) hsp_steps.clear();

            while (ci >= 0 && cj >= 1) {
                if (!single) {
                    const int32_t sup = ci / TB_SUPER;
                    const int32_t stp = (ci - sup * TB_SUPER) / TB_STRIP;
                    if (sup != loaded_super) {
                        const int32_t sup_i0 = sup * TB_SUPER;
                        const int32_t sup_i1 = std::min(bi + 1, sup_i0 + TB_SUPER);
                        const size_t n_in = (size_t)((sup_i1 - sup_i0 + TB_STRIP - 1) / TB_STRIP);
                        if (inner_ckpt.size() < n_in * ring_floats) inner_ckpt.resize(n_in * ring_floats);
                        std::memcpy(ring_state.data(), outer_ckpt.data() + (size_t)sup * ring_floats, ring_floats * sizeof(float));
                        run_fwd(sup_i0, sup_i1, cj, nullptr, TB_STRIP, inner_ckpt.data(), nullptr, nullptr, nullptr);
                        loaded_super = sup;
                        loaded_strip = -1;
                    }
                    if (stp != loaded_strip) {
                        strip_i0 = sup * TB_SUPER + stp * TB_STRIP;
                        const int32_t strip_i1 = std::min(bi + 1, strip_i0 + TB_STRIP);
                        std::memcpy(ring_state.data(), inner_ckpt.data() + (size_t)stp * ring_floats, ring_floats * sizeof(float));
                        run_fwd(strip_i0, strip_i1, cj, bt_strip.data(), 0, nullptr, nullptr, nullptr, nullptr);
                        loaded_strip = stp;
                    }
                }
                const uint8_t packed = bt_strip[(size_t)(ci - strip_i0) * stride + cj];
                if (state == 0) {
                    const uint8_t code = packed & 0x07;
                    if (code == 0) break;
                    if (code <= 3) {
                        q_start = ci; t_start = cj - 1; ++alen;
                        const uint8_t qa_c = q_aa[ci], ta_c = t_aa[cj - 1];
                        if (qa_c == ta_c && qa_c < 20) ++n_id; else ++n_mm;
                        if (want_str) {
                            q_rev.push_back(AA_LUT[qa_c < 22 ? qa_c : 21]);
                            t_rev.push_back(AA_LUT[ta_c < 22 ? ta_c : 21]);
                            if (want_ops) op_rev.push_back(code);
                        }
                        if (want_mgf) {
                            float sub_c = (qa_c == 20 || ta_c == 20) ? stop_pen : 0.0f;
                            if (qa_c < 20 && ta_c < 20) {
                                const uint16_t rv = t_rvq[cj - 1];
                                const float rg = g_cpu_rvq_conf[(t_3d[cj - 1] >> 5) & 7];
                                const int r0 = rv & 15, r1 = 16 + ((rv >> 4) & 15), r2 = 32 + ((rv >> 8) & 15), r3 = 48 + ((rv >> 12) & 15);
                                const float dm_qa = rg * (rvq_cb_T[(size_t)qa_c * 64 + r0]
                                                        + rvq_cb_T[(size_t)qa_c * 64 + r1]
                                                        + rvq_cb_T[(size_t)qa_c * 64 + r2]
                                                        + rvq_cb_T[(size_t)qa_c * 64 + r3]);
                                if (has_sym_pp) {
                                    const int8_t* qdm_r = q_dm_i8 + (int64_t)(qs + ci) * 20;
                                    const int8_t* qdp_r = q_dp_i8 + (int64_t)(qs + ci) * 20;
                                    int32_t cov_i32 = 0;
                                    for (int x = 0; x < 20; ++x) {
                                        const float* rx = rvq_cb_T + (size_t)x * 64;
                                        const float dmx = rg * (rx[r0] + rx[r1] + rx[r2] + rx[r3]);
                                        cov_i32 += (int32_t)qdp_r[x] * (int32_t)(int)std::nearbyintf(std::min(127.0f, std::max(-127.0f, dmx * 32.0f)));
                                    }
                                    sub_c = ((b62_T[(size_t)qa_c * 20 + ta_c] + dm_qa) + (float)qdm_r[ta_c] * 0.03125f) + (float)cov_i32 * (1.0f / 4064.0f);
                                } else {
                                    sub_c = b62_T[(size_t)qa_c * 20 + ta_c] + dm_qa;
                                }
                            }
                            if (code == 2 || code == 3) sub_c -= fs;
                            hsp_steps.push_back({qa_c, ta_c, sub_c});
                        }
                        if (code == 2 || code == 3) { ++n_fs; ++n_go; }
                        const int32_t step_i = (code == 1) ? qs_step : ((code == 2) ? 2 : 4);
                        if (ci < step_i || cj == 1) break;
                        ci -= step_i; --cj;
                    } else if (code == 4) { ++n_go; state = 4; }
                    else { ++n_go; state = 5; }
                } else if (state == 4) {
                    q_start = ci; t_start = cj - 1; ++alen;
                    if (want_str) {
                        const uint8_t ta_c = t_aa[cj - 1];
                        q_rev.push_back((uint8_t)'-');
                        t_rev.push_back(AA_LUT[ta_c < 22 ? ta_c : 21]);
                        if (want_ops) op_rev.push_back(4);
                    }
                    const bool keep_e = (packed & 0x08) != 0;
                    if (want_mgf && !hsp_steps.empty()) hsp_steps.back().dv -= (keep_e ? ge : go);
                    if (cj <= 1) break;
                    --cj; state = keep_e ? 4 : 0;
                } else {
                    q_start = ci; t_start = cj - 1; ++alen;
                    if (want_str) {
                        const uint8_t qa_c = q_aa[ci];
                        q_rev.push_back(AA_LUT[qa_c < 22 ? qa_c : 21]);
                        t_rev.push_back((uint8_t)'-');
                        if (want_ops) op_rev.push_back(5);
                    }
                    const bool keep_i = (packed & 0x10) != 0;
                    if (want_mgf && !hsp_steps.empty()) hsp_steps.back().dv -= (keep_i ? ge : go);
                    if (ci < qs_step) break;
                    ci -= qs_step; state = keep_i ? 5 : 0;
                }
            }
            if (want_mgf) {
                out_mgf[k] = _compute_hsp_ustat_mgf(hsp_steps, b62_T);
            }
            row[0] = q_start; row[1] = q_end; row[2] = t_start; row[3] = t_end;
            row[4] = alen; row[5] = n_id; row[6] = n_mm; row[7] = n_go; row[8] = n_fs;

            if (out_aln_len) out_aln_len[k] = alen;
            if (want_str) {
                const int64_t o0 = out_aln_offsets[k];
                const int64_t cap = out_aln_offsets[k + 1] - o0;
                const int32_t total_c = (int32_t)q_rev.size();
                const int32_t n_cp = (int32_t)std::min<int64_t>(total_c, std::max<int64_t>(0, cap));
                for (int32_t m = 0; m < n_cp; ++m) {
                    out_qaln[o0 + m] = q_rev[(size_t)(total_c - 1 - m)];
                    out_taln[o0 + m] = t_rev[(size_t)(total_c - 1 - m)];
                    if (want_ops) out_ops[o0 + m] = op_rev[(size_t)(total_c - 1 - m)];
                }
            }
            maybe_shrink();
        }
    });
}

} // extern "C"
