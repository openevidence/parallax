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

int32_t parallax_native_abi_version() { return 17; }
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

// Fast parallel C++ two-pass transient CSR seed builder for ONE table (0..5) of a DB block.
// Pass 1 (mode=0): counts keys into indptr[0..n_keys] (indptr has length n_keys + 1, returns total postings).
// Pass 2 (mode=1): fills pt[tot] (uint32 tid) and pp[tot] (uint32 pos, zero 65535 clamp!) in deterministic target order.
int64_t build_block_seed_csr_cpp(
    int32_t n_targets,
    const int64_t* t_offsets, const uint8_t* t_aa, const uint8_t* t_3di, const uint8_t* aa2m11,
    int32_t tbl, int32_t w_m11, int32_t n_m11_keys, int32_t w_3di, int32_t n_3di_keys,
    int32_t stride, int64_t max_df, int32_t mode,
    int64_t* indptr, uint32_t* pt, uint32_t* pp
) {
    const int32_t n_keys = (tbl < 4) ? n_m11_keys : n_3di_keys;
    const int32_t st = (stride < 1) ? 1 : stride;
    const bool fits_u32 = (n_targets <= 0) || (t_offsets[n_targets] < (1LL << 31));
    if (mode == 0) {
        if (fits_u32) {
            std::vector<std::atomic<uint32_t>> cnt((size_t)n_keys);
            _parallax_parallel_chunks(n_keys, 16384, [&](auto&& _next) {
                int32_t _b0, _b1; while (_next(_b0, _b1))
                for (int32_t i = _b0; i < _b1; ++i) cnt[i].store(0u, std::memory_order_relaxed);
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
                        if (k >= 0) cnt[k].fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            });
            int64_t acc = 0; indptr[0] = 0;
            for (int32_t i = 0; i < n_keys; ++i) {
                int64_t c = (int64_t)cnt[i].load(std::memory_order_relaxed);
                if (max_df > 0 && c > max_df) c = 0;
                acc += c; indptr[i + 1] = acc;
            }
            return acc;
        }
        std::vector<std::atomic<int64_t>> cnt((size_t)n_keys);
        for (int32_t i = 0; i < n_keys; ++i) cnt[i].store(0, std::memory_order_relaxed);
        _parallax_parallel_chunks(n_targets, 256, [&](auto&& _next) {
            int32_t _b0, _b1; while (_next(_b0, _b1))
            for (int32_t ti = _b0; ti < _b1; ++ti) {
                int64_t ts = t_offsets[ti]; int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
                const uint8_t* aa = t_aa + ts; const uint8_t* s3 = t_3di + ts;
                for (int32_t pos = 0; pos < Lt; pos += st) {
                    int32_t k = (tbl < 4)
                        ? _seed_key_aa(aa, aa2m11, pos, Lt, 1, tbl, w_m11, n_m11_keys)
                        : _seed_key_3di(aa, s3, pos, Lt, 1, tbl, w_3di, n_3di_keys);
                    if (k >= 0) cnt[k].fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
        int64_t acc = 0; indptr[0] = 0;
        for (int32_t i = 0; i < n_keys; ++i) {
            int64_t c = cnt[i].load(std::memory_order_relaxed);
            if (max_df > 0 && c > max_df) c = 0;
            acc += c; indptr[i + 1] = acc;
        }
        return acc;
    } else {
        if (fits_u32) {
            std::vector<std::atomic<uint32_t>> cur((size_t)n_keys);
            _parallax_parallel_chunks(n_keys, 16384, [&](auto&& _next) {
                int32_t _b0, _b1; while (_next(_b0, _b1))
                for (int32_t i = _b0; i < _b1; ++i) cur[i].store((uint32_t)indptr[i], std::memory_order_relaxed);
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
                        if (k >= 0 && indptr[k + 1] > indptr[k]) {
                            uint32_t idx = cur[k].fetch_add(1u, std::memory_order_relaxed);
                            pt[idx] = (uint32_t)ti; pp[idx] = (uint32_t)pos;
                        }
                    }
                }
            });
            return indptr[n_keys];
        }
        std::vector<std::atomic<int64_t>> cur((size_t)n_keys);
        for (int32_t i = 0; i < n_keys; ++i) cur[i].store(indptr[i], std::memory_order_relaxed);
        _parallax_parallel_chunks(n_targets, 256, [&](auto&& _next) {
            int32_t _b0, _b1; while (_next(_b0, _b1))
            for (int32_t ti = _b0; ti < _b1; ++ti) {
                int64_t ts = t_offsets[ti]; int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
                const uint8_t* aa = t_aa + ts; const uint8_t* s3 = t_3di + ts;
                for (int32_t pos = 0; pos < Lt; pos += st) {
                    int32_t k = (tbl < 4)
                        ? _seed_key_aa(aa, aa2m11, pos, Lt, 1, tbl, w_m11, n_m11_keys)
                        : _seed_key_3di(aa, s3, pos, Lt, 1, tbl, w_3di, n_3di_keys);
                    if (k >= 0 && indptr[k + 1] > indptr[k]) {
                        int64_t idx = cur[k].fetch_add(1, std::memory_order_relaxed);
                        pt[idx] = (uint32_t)ti; pp[idx] = (uint32_t)pos;
                    }
                }
            }
        });
        return indptr[n_keys];
    }
}

static inline float ungapped_diag_dual(
    const uint8_t* q_aa, const uint8_t* q_3d, const float* q_al, const float* q_bi,
    int32_t q_len, int32_t q_pos, int32_t q_step,
    const uint8_t* t_aa, const uint8_t* t_3d, const uint8_t* t_bi, int32_t t_len, int32_t t_pos,
    const float* b62, const float* m3di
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
                sj = (1.0f - al) * se + al * (((q3_v < 20 && t3_v < 20) ? m3di[q3_v * 20 + t3_v] : 0.0f) - bv);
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
                sj = (1.0f - al) * se + al * (((q3_v < 20 && t3_v < 20) ? m3di[q3_v * 20 + t3_v] : 0.0f) - bv);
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
    if (W <= 0 || n_targets <= 0) return;

    const int64_t* tbl_ind[6] = {m6_ind, m6s_ind, m6a_ind, m6b_ind, d5_ind, d5s_ind};
    const uint32_t* tbl_t[6]  = {m6_t,   m6s_t,   m6a_t,   m6b_t,   d5_t,   d5s_t};
    const uint32_t* tbl_p[6]  = {m6_p,   m6s_p,   m6a_p,   m6b_p,   d5_p,   d5s_p};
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

            for (int pass = 0; pass < 2; ++pass) {
                for (int t_id = 0; t_id < 6; ++t_id) {
                    if (t_id < 4 && !use_aa) continue;
                    if (t_id >= 4 && !use_3di) continue;
                    const int64_t* ind = tbl_ind[t_id];
                    const uint32_t* pt_arr = tbl_t[t_id];
                    const uint32_t* pp_arr = tbl_p[t_id];
                    for (int32_t pos = 0; pos < q_len; ++pos) {
                        int32_t key = (t_id < 4)
                            ? _seed_key_aa(q_aa_w, aa2m11, pos, q_len, qs_step, t_id, w_m11, n_m11_keys)
                            : _seed_key_3di(q_aa_w, q_3d_w, pos, q_len, qs_step, t_id, w_3di, n_3di_keys);
                        if (key < 0) continue;
                        int64_t ls = ind[key], le = ind[key + 1];
                        int64_t df = le - ls;
                        if (df <= 0 || df > max_df) continue;
                        for (int64_t p_idx = ls; p_idx < le; ++p_idx) {
                            int32_t tid = (int32_t)pt_arr[p_idx];
                            int32_t tpos = (int32_t)pp_arr[p_idx];
                            int32_t diag = (qs_step == 1) ? (pos - tpos) : (pos - 3 * tpos);
                            if (pass == 0) {
                                int64_t ts = t_offsets[tid], te = t_offsets[tid + 1];
                                const uint8_t* tb_ptr = (t_bias_flat != nullptr) ? (t_bias_flat + ts) : nullptr;
                                float u = ungapped_diag_dual(
                                    q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, qs_step,
                                    t_aa_flat + ts, t_3di_flat + ts, tb_ptr, (int32_t)(te - ts), tpos, b62, m3di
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
                                    t_aa_flat + ts, t_3di_flat + ts, tb_ptr, (int32_t)(te - ts), tpos, b62, m3di
                                );
                                if (u >= 2.0f && u > sl->b2_sc) sl->b2_sc = u;
                            }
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

// =============================================================================
// 3. UNIFIED 2-LEVEL GRIEWANK O(L_t) LINEAR-SPACE EXACT 3-STATE GOTOH TRACEBACK
//    Bit-for-bit identical IEEE-754 float32 recurrence and tie-breaking to full
//    O(Lq * Lt) table across all lengths, while bounding memory on 36,000-AA Titin
//    (108,000 nt x 36,000 AA = 3.89B cells) from 3.89 GB down to ~140 MB.
// =============================================================================
static inline void _fsw3_tb_forward_range(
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
    float* best_io, int32_t* bi_io, int32_t* bj_io
) {
    float* H_ring = ring_state;
    float* I_ring = ring_state + 8 * stride;
    const size_t ring_floats = 16 * stride;
    float best = best_io ? *best_io : 0.0f;
    int32_t bi = bi_io ? *bi_io : 0;
    int32_t bj = bj_io ? *bj_io : 0;

    for (int32_t i = i_begin; i < i_end; ++i) {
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
            for (int32_t j = 1; j <= Lt; ++j) {
                int32_t jm1 = j - 1;
                int ta = t_aa[jm1];
                float s_ij;
                if (ta == 20) { s_ij = stop_pen; }
                else if (ta >= 20) { s_ij = -0.25f; }
                else {
                    uint16_t rc = t_rvq[jm1];
                    float rg = g_cpu_rvq_conf[(t_3d[jm1] >> 5) & 7];
                    s_ij = br[ta] + rg * (rr[rc & 15] + rr[16 + ((rc >> 4) & 15)]
                         + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)]);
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
                H_cur[j] = h_val; H_prev = h_val;
                if (bt_row != nullptr) bt_row[j] = code | e_ext_bit | i_ext_bit;
                if (best_io != nullptr && h_val > best) { best = h_val; bi = i; bj = j; }
            }
        } else {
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
                    float s_evo = br[ta] + rg * (rr[rc & 15] + rr[16 + ((rc >> 4) & 15)]
                                + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)]);
                    int t3d = (int)(t3_raw & 0x1F);
                    float al_eff = std::min(1.0f, al * TCONF_SQRT_LUT[(t3_raw >> 5) & 7]);
                    float s3_v = (t3d < 20) ? ((pr != nullptr) ? ((float)pr[t3d] * 0.0625f) : ((mr != nullptr) ? mr[t3d] : 0.0f)) : 0.0f;
                    float b_val = has_tb ? (0.5f * (qbi + (float)t_bi[jm1] * 0.02f)) : qbi;
                    s_ij = (1.0f - al_eff) * s_evo + al_eff * (s3_v - b_val);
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
                H_cur[j] = h_val; H_prev = h_val;
                if (bt_row != nullptr) bt_row[j] = code | e_ext_bit | i_ext_bit;
                if (best_io != nullptr && h_val > best) { best = h_val; bi = i; bj = j; }
            }
        }
    }
    if (best_io != nullptr) { *best_io = best; *bi_io = bi; *bj_io = bj; }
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
    if (P <= 0) return;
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

} // extern "C"
