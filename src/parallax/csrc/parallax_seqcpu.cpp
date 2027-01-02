// PARALLAX Sequence-Only Fast CPU Native Engine (ABI v11)
// - Portable across Linux x86_64 (runtime AVX2 and AVX-512 dispatch, no global SIMD flags),
//   Linux aarch64, and macOS Apple Silicon (exact bit-identical scalar fallback).
// - Integer NCBI BLOSUM62 half-bit alignment and deterministic tie-breaking.
// Compiled with: -O3 -fPIC -shared -fopenmp -std=c++17 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cfenv>
#include <numeric>
#include <limits>
#include <utility>
#include <unordered_set>
#include <cstring>
#include <atomic>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(PARALLAX_DISABLE_RUNTIME_AVX2)
#include <immintrin.h>
#define PARALLAX_X86_RUNTIME_AVX2 1
#if __has_include(<avx512vbmiintrin.h>) && __has_include(<avx512vpopcntdqintrin.h>)
#define PARALLAX_X86_RUNTIME_AVX512 1
#endif
#endif

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i16 = int16_t;
using i32 = int32_t;
using i64 = int64_t;

#include "aa_dependence.hpp"

struct Aligned { int i; u8 a; float dv = 0.0f; };
using Path = std::vector<Aligned>;


// Exact NCBI BLOSUM62 integer half-bit matrix in PARALLAX alphabetical order: ACDEFGHIKLMNPQRSTVWY (0..19)
static const int8_t B62_I8[20][20] = {
    { 4, 0,-2,-1,-2, 0,-2,-1,-1,-1,-1,-2,-1,-1,-1, 1, 0, 0,-3,-2}, // A (0)
    { 0, 9,-3,-4,-2,-3,-3,-1,-3,-1,-1,-3,-3,-3,-3,-1,-1,-1,-2,-2}, // C (1)
    {-2,-3, 6, 2,-3,-1,-1,-3,-1,-4,-3, 1,-1, 0,-2, 0,-1,-3,-4,-3}, // D (2)
    {-1,-4, 2, 5,-3,-2, 0,-3, 1,-3,-2, 0,-1, 2, 0, 0,-1,-2,-3,-2}, // E (3)
    {-2,-2,-3,-3, 6,-3,-1, 0,-3, 0, 0,-3,-4,-3,-3,-2,-2,-1, 1, 3}, // F (4)
    { 0,-3,-1,-2,-3, 6,-2,-4,-2,-4,-3, 0,-2,-2,-2, 0,-2,-3,-2,-3}, // G (5)
    {-2,-3,-1, 0,-1,-2, 8,-3,-1,-3,-2, 1,-2, 0, 0,-1,-2,-3,-2, 2}, // H (6)
    {-1,-1,-3,-3, 0,-4,-3, 4,-3, 2, 1,-3,-3,-3,-3,-2,-1, 3,-3,-1}, // I (7)
    {-1,-3,-1, 1,-3,-2,-1,-3, 5,-2,-1, 0,-1, 1, 2, 0,-1,-2,-3,-2}, // K (8)
    {-1,-1,-4,-3, 0,-4,-3, 2,-2, 4, 2,-3,-3,-2,-2,-2,-1, 1,-2,-1}, // L (9)
    {-1,-1,-3,-2, 0,-3,-2, 1,-1, 2, 5,-2,-2, 0,-1,-1,-1, 1,-1,-1}, // M (10)
    {-2,-3, 1, 0,-3, 0, 1,-3, 0,-3,-2, 6,-2, 0, 0, 1, 0,-3,-4,-2}, // N (11)
    {-1,-3,-1,-1,-4,-2,-2,-3,-1,-3,-2,-2, 7,-1,-2,-1,-1,-2,-4,-3}, // P (12)
    {-1,-3, 0, 2,-3,-2, 0,-3, 1,-2, 0, 0,-1, 5, 1, 0,-1,-2,-2,-1}, // Q (13)
    {-1,-3,-2, 0,-3,-2, 0,-3, 2,-2,-1, 0,-2, 1, 5,-1,-1,-3,-3,-2}, // R (14)
    { 1,-1, 0, 0,-2, 0,-1,-2, 0,-2,-1, 1,-1, 0,-1, 4, 1,-2,-3,-2}, // S (15)
    { 0,-1,-1,-1,-2,-2,-2,-1,-1,-1,-1, 0,-1,-1,-1, 1, 5, 0,-2,-2}, // T (16)
    { 0,-1,-3,-2,-1,-3,-3, 3,-2, 1, 1,-3,-2,-2,-3,-2, 0, 4,-3,-1}, // V (17)
    {-3,-2,-4,-3, 1,-2,-2,-3,-3,-2,-1,-4,-4,-2,-3,-3,-2,-3,11, 2}, // W (18)
    {-2,-2,-3,-2, 3,-3, 2,-1,-2,-1,-1,-2,-3,-1,-2,-2,-2,-1, 2, 7}, // Y (19)
};

// Exact 11-letter BLOSUM62 reduced alphabet in PARALLAX alphabetical order: ACDEFGHIKLMNPQRSTVWY
static const u8 AA_TO_R11_20[20] = {
    6, 9, 3, 3, 1, 7, 10, 0, 2, 0, 0, 4, 8, 4, 2, 5, 5, 0, 1, 1
};
static inline u8 aa_to_r11(u8 a) { return (a < 20) ? AA_TO_R11_20[a] : 255; }

// Exact within-R11-class ordinal (0..3 -> 2 bits/AA) and same-class BLOSUM62 score LUT (20 x 4 = 80 bytes).
// R11 classes: 0={I,L,M,V}, 1={F,W,Y}, 2={K,R}, 3={D,E}, 4={N,Q}, 5={S,T}, 6={A}, 7={G}, 8={P}, 9={C}, 10={H}.
// Alphabetical AA index: A(0) C(1) D(2) E(3) F(4) G(5) H(6) I(7) K(8) L(9) M(10) N(11) P(12) Q(13) R(14) S(15) T(16) V(17) W(18) Y(19)
static const u8 AA_R11_ORD_20[20] = {
    0, // A (class 6: {A})
    0, // C (class 9: {C})
    0, // D (class 3: {D,E})
    1, // E (class 3: {D,E})
    0, // F (class 1: {F,W,Y})
    0, // G (class 7: {G})
    0, // H (class 10: {H})
    0, // I (class 0: {I,L,M,V})
    0, // K (class 2: {K,R})
    1, // L (class 0: {I,L,M,V})
    2, // M (class 0: {I,L,M,V})
    0, // N (class 4: {N,Q})
    0, // P (class 8: {P})
    1, // Q (class 4: {N,Q})
    1, // R (class 2: {K,R})
    0, // S (class 5: {S,T})
    1, // T (class 5: {S,T})
    3, // V (class 0: {I,L,M,V})
    1, // W (class 1: {F,W,Y})
    2, // Y (class 1: {F,W,Y})
};

static const u8 R11_MEMBER_AA[11][4] = {
    { 7,  9, 10, 17}, // 0: I, L, M, V
    { 4, 18, 19,  4}, // 1: F, W, Y
    { 8, 14,  8,  8}, // 2: K, R
    { 2,  3,  2,  2}, // 3: D, E
    {11, 13, 11, 11}, // 4: N, Q
    {15, 16, 15, 15}, // 5: S, T
    { 0,  0,  0,  0}, // 6: A
    { 5,  5,  5,  5}, // 7: G
    {12, 12, 12, 12}, // 8: P
    { 1,  1,  1,  1}, // 9: C
    { 6,  6,  6,  6}, // 10: H
};

static inline u32 bit_width_u32(u32 v) {
    u32 w = 0;
    while (v != 0u) { v >>= 1; ++w; }
    return w;
}

// Retain the original ABI v7 seed export for native clients. The Python
// search path constructs projective keys below, not a union of two filters.
// 8 orthogonal weight-7 spaced-seed shapes (first 4 = balanced w7; spans 11..15)
static constexpr int MAX_SHAPES_W7 = 8;
static const int SHAPE7_OFF[MAX_SHAPES_W7][7] = {
    {0, 1, 2, 4, 6, 8, 10},
    {0, 1, 3, 4, 7, 9, 11},
    {0, 2, 3, 5, 6, 9, 12},
    {0, 1, 4, 5, 8, 10, 13},
    {0, 2, 4, 5, 7, 11, 13},
    {0, 1, 2, 5, 7, 10, 14},
    {0, 3, 4, 6, 8, 9, 12},
    {0, 1, 3, 6, 7, 11, 14},
};
static const int SHAPE7_SPAN[MAX_SHAPES_W7] = {11, 12, 13, 14, 14, 15, 13, 15};
static constexpr int SEED_WEIGHT_W7 = 7;

// UniProtKB/Swiss-Prot empirical amino-acid background frequencies (float32-matched to tables.py AA_BG_PROBS)
static const float AA_BG_20_F32[20] = {
    0.0825f, 0.0138f, 0.0546f, 0.0672f, 0.0386f,
    0.0707f, 0.0227f, 0.0591f, 0.0580f, 0.0965f,
    0.0241f, 0.0406f, 0.0474f, 0.0393f, 0.0553f,
    0.0665f, 0.0536f, 0.0686f, 0.0110f, 0.0292f
};

// Exact Karlin-Altschul conditional zero-log-odds boundary for a single R11 weight-7 seed:
//   LLR(S_w | R11_w) >= 0  <=>  S_w >= ceil((w / lambda_u) * ln(P_alt(R11_1) / P_null(R11_1)))
static inline int derive_r11_zero_llr_seed_score() {
    double pi[20], s_pi = 0.0;
    for (int a = 0; a < 20; ++a) s_pi += (double)AA_BG_20_F32[a];
    for (int a = 0; a < 20; ++a) pi[a] = (double)AA_BG_20_F32[a] / s_pi;
    double lo = 1e-4, hi = 1.0;
    for (int it = 0; it < 64; ++it) {
        const double mid = 0.5 * (lo + hi);
        double mgf = 0.0;
        for (int a = 0; a < 20; ++a)
            for (int b = 0; b < 20; ++b)
                mgf += pi[a] * pi[b] * std::exp(mid * (double)B62_I8[a][b]);
        if (mgf > 1.0) hi = mid;
        else lo = mid;
    }
    const double lam_u = 0.5 * (lo + hi);
    double p_alt = 0.0, p_nul = 0.0;
    for (int a = 0; a < 20; ++a) {
        for (int b = 0; b < 20; ++b) {
            if (AA_TO_R11_20[a] == AA_TO_R11_20[b]) {
                const double p0 = pi[a] * pi[b];
                p_nul += p0;
                p_alt += p0 * std::exp(lam_u * (double)B62_I8[a][b]);
            }
        }
    }
    return (int)std::ceil(((double)SEED_WEIGHT_W7 / lam_u) * std::log(p_alt / p_nul));
}


static inline u32 mix_u32(u32 key) {
    u32 x = key * 0x9E3779B1u;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    return x;
}

static inline bool extract_key_r11_w7(const u8* rbuf, int pos, int sh, u32& out_key) {
    const int* off = SHAPE7_OFF[sh];
    u32 r0 = rbuf[pos + off[0]], r1 = rbuf[pos + off[1]], r2 = rbuf[pos + off[2]], r3 = rbuf[pos + off[3]];
    u32 r4 = rbuf[pos + off[4]], r5 = rbuf[pos + off[5]], r6 = rbuf[pos + off[6]];
    if ((r0 | r1 | r2 | r3 | r4 | r5 | r6) & 0xF0u) return false;
    out_key = (r0 << 24) | (r1 << 20) | (r2 << 16) | (r3 << 12) | (r4 << 8) | (r5 << 4) | r6;
    return true;
}

static std::atomic<int> g_force_scalar{0};

extern "C" void fast_cpu_set_force_scalar(int enable) {
    g_force_scalar.store(enable ? 1 : 0, std::memory_order_relaxed);
}

static inline bool cpu_supports_avx2_runtime() {
    if (g_force_scalar.load(std::memory_order_relaxed) != 0) return false;
#if defined(PARALLAX_X86_RUNTIME_AVX2)
    static const bool has_avx2 = ([]() -> bool {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
    })();
    return has_avx2;
#else
    return false;
#endif
}

extern "C" int32_t parallax_seqcpu_abi_version() { return 16; }
extern "C" void fast_cpu_set_num_threads(int32_t n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads((int)n);
#else
    (void)n;
#endif
}
extern "C" int32_t fast_cpu_get_max_threads() {
#ifdef _OPENMP
    return (int32_t)omp_get_max_threads();
#else
    return 1;
#endif
}
static inline int dynamic_pow2_bins(int n_threads, int min_bins = 64, int max_bins = 4096) {
    int target = std::max(min_bins, n_threads * 2);
    int p = 1;
    while (p < target && p < max_bins) p <<= 1;
    return p;
}
extern "C" int32_t parallax_seqcpu_has_avx2() { return cpu_supports_avx2_runtime() ? 1 : 0; }

// =============================================================================
// 1. Parallel 1-Pass R11 Weight-7 Prefilter (balanced sensitivity + speed)
// =============================================================================
static inline u64 pack_ords14_tag(u32 tag, u8 a0, u8 a1, u8 a2, u8 a3, u8 a4, u8 a5, u8 a6) {
    u64 ords = (u64)AA_R11_ORD_20[a0]
             | ((u64)AA_R11_ORD_20[a1] << 2)
             | ((u64)AA_R11_ORD_20[a2] << 4)
             | ((u64)AA_R11_ORD_20[a3] << 6)
             | ((u64)AA_R11_ORD_20[a4] << 8)
             | ((u64)AA_R11_ORD_20[a5] << 10)
             | ((u64)AA_R11_ORD_20[a6] << 12);
    return ords | ((u64)tag << 14);
}

static inline int ungapped_xdrop_s1_end(
    const u8* __restrict__ q, int qlen, int qp,
    const u8* __restrict__ t, int tlen, int tp,
    int span, int xdrop, const int8_t b62_32[1024], int& out_end_tp, int* covered = nullptr
) {
    if (span <= 0 || qp < 0 || tp < 0 || qp + span > qlen || tp + span > tlen) { if (covered) *covered = tp; out_end_tp = tp; return 0; }
    int cur = 0, best_f = 0;
    const int max_f = std::min(qlen - qp, tlen - tp);
    const u8* __restrict__ qf = q + qp;
    const u8* __restrict__ tf = t + tp;
    int d = 0;
    int peak = 0, stop = max_f;
    const int lim0 = std::min(span, max_f);
    for (; d < lim0; ++d) {
        cur += (int)b62_32[((int)qf[d] << 5) | (int)tf[d]];
        if (cur > best_f) { best_f = cur; peak = d + 1; }
        if (cur < 0) stop = std::min(stop, d);
    }
    for (; d < max_f; ++d) {
        cur += (int)b62_32[((int)qf[d] << 5) | (int)tf[d]];
        if (cur > best_f) { best_f = cur; peak = d + 1; }
        else if (best_f - cur > xdrop) { ++d; break; }
        if (cur < 0) stop = std::min(stop, d);
    }
    if (covered) *covered = tp + std::min(peak, stop);
    out_end_tp = tp + d;
    cur = 0;
    int best_b = 0;
    const int max_b = std::min(qp, tp);
    for (int db = 1; db <= max_b; ++db) {
        cur += (int)b62_32[((int)qf[-db] << 5) | (int)tf[-db]];
        if (cur > best_b) best_b = cur;
        else if (best_b - cur > xdrop) break;
    }
    return best_f + best_b;
}

static void _fast_cpu_prefilter_r11_w7_core(
    i64 Nq, const i64* q_offsets, const u8* q_aa_flat, int q_stride,
    i64 Nt, const i64* t_offsets, const u8* t_aa_flat,
    int n_shapes, int min_ungap, int xdrop, int top_k, int diag_win,
    i32* out_t_idx, i16* out_scores, i32* out_qpos, i32* out_tpos, i32* out_counts
) {
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif

    int8_t b62_32[1024];
    for (int a = 0; a < 32; ++a) {
        int aa = (a < 22) ? a : 21;
        for (int b = 0; b < 32; ++b) {
            int bb = (b < 22) ? b : 21;
            b62_32[(a << 5) | b] = (aa < 20 && bb < 20) ? B62_I8[aa][bb] : ((aa == 20 || bb == 20) ? (int8_t)-4 : (int8_t)-1);
        }
    }

    int8_t b62_ord[20][4];
    for (int ta = 0; ta < 20; ++ta) {
        u8 cls = AA_TO_R11_20[ta];
        for (int o = 0; o < 4; ++o) b62_ord[ta][o] = B62_I8[ta][R11_MEMBER_AA[cls][o]];
    }

    const int n_fr = (q_stride == 3) ? 3 : 1;
    const i64 Nf = Nq * n_fr;
    std::vector<i64> f_off((size_t)(Nf + 1), 0);
    int max_flen = 0;
    for (i64 qi = 0; qi < Nq; ++qi) {
        int qlen = (int)(q_offsets[qi + 1] - q_offsets[qi]);
        if (n_fr == 1) {
            f_off[(size_t)(qi + 1)] = f_off[(size_t)qi] + qlen;
            if (qlen > max_flen) max_flen = qlen;
        } else {
            for (int f = 0; f < 3; ++f) {
                int fl = (qlen > f) ? ((qlen - f + 2) / 3) : 0;
                f_off[(size_t)(qi * 3 + f + 1)] = f_off[(size_t)(qi * 3 + f)] + fl;
                if (fl > max_flen) max_flen = fl;
            }
        }
    }
    const i64 tot_f_aa = f_off[(size_t)Nf];
    std::vector<u8> f_aa((size_t)tot_f_aa);
    std::vector<u8> f_red((size_t)tot_f_aa);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (i64 qi = 0; qi < Nq; ++qi) {
        const u8* qa = q_aa_flat + q_offsets[qi];
        int qlen = (int)(q_offsets[qi + 1] - q_offsets[qi]);
        if (n_fr == 1) {
            i64 d0 = f_off[(size_t)qi];
            for (int p = 0; p < qlen; ++p) {
                u8 a = qa[p];
                f_aa[(size_t)(d0 + p)] = (a < 22u) ? a : (u8)21u;
                f_red[(size_t)(d0 + p)] = aa_to_r11(a);
            }
        } else {
            for (int f = 0; f < 3; ++f) {
                i64 d0 = f_off[(size_t)(qi * 3 + f)];
                int fl = (int)(f_off[(size_t)(qi * 3 + f + 1)] - d0);
                for (int a = 0; a < fl; ++a) {
                    u8 c = qa[f + a * 3];
                    f_aa[(size_t)(d0 + a)] = (c < 22u) ? c : (u8)21u;
                    f_red[(size_t)(d0 + a)] = aa_to_r11(c);
                }
            }
        }
    }

    const u32 est_seeds = (tot_f_aa > 0x7FFFFFFFLL) ? 0x7FFFFFFFu : (u32)tot_f_aa;
    const u32 BB = (est_seeds < 180000u) ? 21u : ((est_seeds < 450000u) ? 22u : ((est_seeds < 1200000u) ? 23u : 24u));
    const u32 BM = (1u << BB) - 1u;
    const u32 HB = (est_seeds < 250000u) ? 18u : ((est_seeds < 800000u) ? 19u : 21u);
    const u32 HS = 1u << HB, HM = HS - 1u;

    static constexpr u32 TAG_SHIFT = 14u;
    const u32 tag_bits = 32u - HB;
    const u64 packed_tag_mask = ((1ULL << tag_bits) - 1ULL) << TAG_SHIFT;
    const u32 address_shift = TAG_SHIFT + tag_bits;
    const u32 address_bits = 64u - address_shift;
    const u64 addr_lo_mask = (1ULL << address_bits) - 1ULL;

    const u32 row_bits = (Nf <= 1) ? 0u : bit_width_u32((u32)(Nf - 1));
    const u32 pos_bits = (max_flen <= 1) ? 0u : bit_width_u32((u32)(max_flen - 1));
    const u64 pos_mask = (pos_bits == 0u) ? 0ULL : ((1ULL << pos_bits) - 1ULL);
    const bool use_spill = (row_bits + pos_bits) > address_bits;

    static const int s7_single = derive_r11_zero_llr_seed_score();
    if (min_ungap <= 0) min_ungap = s7_single;
    struct Cand { i32 t_idx; i16 score; i32 q_pos; i32 t_pos; };
    auto cmp_cand = [](const Cand& a, const Cand& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.t_idx < b.t_idx;
    };
    std::vector<std::vector<Cand>> global_cands((size_t)Nq);
    for (i64 qi = 0; qi < Nq; ++qi) global_cands[(size_t)qi].reserve((size_t)std::min(top_k, 64));
    std::vector<i16> kth_thr((size_t)Nq, (i16)min_ungap);

    struct DiagEntry { u64 key; i32 last_j; i32 end_tp; i32 stamp; };
    const int N_BINS = dynamic_pow2_bins(n_threads);
    struct ThrWork {
        std::vector<i32> seen_t;
        std::vector<i16> best_s;
        std::vector<i32> best_qp, best_tp;
        std::vector<u32> touched;
        struct HJ { int j; u32 hv; u32 s0, s1; };
        std::vector<HJ> hq;
        std::vector<DiagEntry> dtab;
        u32 dmask = 511u;
        u32 dused = 0u;
        std::vector<std::vector<std::pair<u32, Cand>>> bins;

        inline DiagEntry* lookup_or_insert(u64 key, i32 stamp, int cur_j, int diag_win, bool& found) {
            if ((dused + 1u) * 2u >= (dmask + 1u)) {
                u32 live = 0u;
                for (const auto& e : dtab) {
                    if (e.stamp == stamp && ((cur_j - e.last_j <= diag_win) || (e.end_tp >= cur_j))) ++live;
                }
                u32 new_sz = (u32)dtab.size();
                while ((live + 1u) * 2u >= new_sz) new_sz <<= 1;
                std::vector<DiagEntry> nd(new_sz, {0ULL, -1000000, -1, -1});
                u32 nm = new_sz - 1u;
                u32 nu = 0u;
                for (const auto& e : dtab) {
                    if (e.stamp == stamp && ((cur_j - e.last_j <= diag_win) || (e.end_tp >= cur_j))) {
                        u32 p = (u32)((e.key * 11400714819323198485ULL) >> 32) & nm;
                        while (nd[p].stamp == stamp) p = (p + 1u) & nm;
                        nd[p] = e;
                        nu++;
                    }
                }
                dtab.swap(nd);
                dmask = nm;
                dused = nu;
            }
            u32 p = (u32)((key * 11400714819323198485ULL) >> 32) & dmask;
            while (dtab[p].stamp == stamp) {
                if (dtab[p].key == key) { found = true; return &dtab[p]; }
                p = (p + 1u) & dmask;
            }
            found = false;
            dtab[p] = {key, -1000000, -1, stamp};
            dused++;
            return &dtab[p];
        }
    };
    std::vector<ThrWork> twork(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        twork[t].seen_t.assign((size_t)Nq, -1);
        twork[t].best_s.assign((size_t)Nq, 0);
        twork[t].best_qp.assign((size_t)Nq, 0);
        twork[t].best_tp.assign((size_t)Nq, 0);
        twork[t].touched.reserve(128);
        twork[t].hq.reserve(256);
        twork[t].dtab.assign(512u, {0ULL, -1000000, -1, -1});
        twork[t].dmask = 511u;
        twork[t].bins.resize((size_t)N_BINS);
    }

    constexpr i64 T_CHUNK = 32768;
    const int PB = std::min((int)HS, dynamic_pow2_bins(n_threads));
    const u32 b_per_p = HS / (u32)PB;
    struct RawQSeed { u64 hot; u32 hv; u32 hi; };
    static_assert(sizeof(RawQSeed) == 16, "RawQSeed must stay 16 bytes");
    std::vector<std::vector<u8>> thr_tred(n_threads), thr_taa(n_threads);
    for (int t = 0; t < n_threads; ++t) thr_tred[t].reserve(2048);

    // Stream 1 shape at a time so each shape's 4 MB Bloom filter stays hot in L2 cache.
    const int n_groups = n_shapes;

    struct ShapeTable {
        std::vector<u32> h_off;
        std::vector<u64> bloom;
        std::vector<u64> h_hot;
        std::vector<u32> h_spill;
    };

    auto build_shape_table = [&](int sh, ShapeTable& st) {
        const int span = SHAPE7_SPAN[sh];
        const int* off = SHAPE7_OFF[sh];
        st.h_off.assign(HS + 1, 0u);
        st.bloom.assign(1u << (BB - 6), 0ULL);
        std::vector<std::vector<std::vector<RawQSeed>>> thr_part(n_threads, std::vector<std::vector<RawQSeed>>(PB));
        #ifdef _OPENMP
        #pragma omp parallel
        #endif
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            auto& myp = thr_part[tid];
            #ifdef _OPENMP
            #pragma omp for schedule(dynamic, 64)
            #endif
            for (i64 fi = 0; fi < Nf; ++fi) {
                i64 fs = f_off[(size_t)fi], fe = f_off[(size_t)(fi + 1)];
                int flen = (int)(fe - fs);
                const u8* fr = f_red.data() + fs;
                const u8* fa = f_aa.data() + fs;
                for (int pos = 0; pos <= flen - span; ++pos) {
                    u32 key;
                    if (!extract_key_r11_w7(fr, pos, sh, key)) continue;
                    u32 hv = mix_u32(key);
                    u32 b = hv & HM;
                    u64 pk = pack_ords14_tag(
                        hv >> HB,
                        fa[pos + off[0]], fa[pos + off[1]], fa[pos + off[2]], fa[pos + off[3]],
                        fa[pos + off[4]], fa[pos + off[5]], fa[pos + off[6]]
                    );
                    u64 addr = ((u64)fi << pos_bits) | (u64)(u32)pos;
                    u64 hot_w = pk | ((addr & addr_lo_mask) << address_shift);
                    u32 hi_w = use_spill ? (u32)(addr >> address_bits) : 0u;
                    myp[b / b_per_p].push_back({hot_w, hv, hi_w});
                }
            }
        }
        std::vector<u32> p_tot(PB, 0u), p_base(PB + 1, 0u);
        for (int p = 0; p < PB; ++p) {
            u32 s = 0;
            for (int t = 0; t < n_threads; ++t) s += (u32)thr_part[t][p].size();
            p_tot[p] = s;
        }
        u32 tot = 0;
        for (int p = 0; p < PB; ++p) { p_base[p] = tot; tot += p_tot[p]; }
        p_base[PB] = tot;
        st.h_hot.resize(tot);
        if (use_spill) st.h_spill.resize(tot);
        else st.h_spill.clear();
        st.h_off[HS] = tot;

        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1)
        #endif
        for (int p = 0; p < PB; ++p) {
            u32 b0 = (u32)p * b_per_p;
            std::vector<u32> lcnt(b_per_p, 0u);
            for (int t = 0; t < n_threads; ++t)
                for (const auto& s : thr_part[t][p]) lcnt[(s.hv & HM) - b0]++;
            u32 run = p_base[p];
            for (u32 lb = 0; lb < b_per_p; ++lb) { st.h_off[b0 + lb] = run; run += lcnt[lb]; }
            std::vector<u32> lcur(b_per_p);
            for (u32 lb = 0; lb < b_per_p; ++lb) lcur[lb] = st.h_off[b0 + lb];
            if (use_spill) {
                for (int t = 0; t < n_threads; ++t) {
                    for (const auto& s : thr_part[t][p]) {
                        u32 ie = lcur[(s.hv & HM) - b0]++;
                        st.h_hot[ie] = s.hot;
                        st.h_spill[ie] = s.hi;
                    }
                    std::vector<RawQSeed>().swap(thr_part[t][p]);
                }
            } else {
                for (int t = 0; t < n_threads; ++t) {
                    for (const auto& s : thr_part[t][p]) {
                        u32 ie = lcur[(s.hv & HM) - b0]++;
                        st.h_hot[ie] = s.hot;
                    }
                    std::vector<RawQSeed>().swap(thr_part[t][p]);
                }
            }
        }
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (u32 b = 0; b < HS; ++b) {
            u32 s0 = st.h_off[b], s1 = st.h_off[b + 1];
            for (u32 e = s0; e < s1; ++e) {
                u32 hv = ((u32)((st.h_hot[e] & packed_tag_mask) >> TAG_SHIFT) << HB) | b;
                u32 bb = hv & BM;
                u64 bm = (1ULL << (bb & 63u)) | (1ULL << ((hv >> 24) & 63u));
                __atomic_fetch_or(&st.bloom[bb >> 6], bm, __ATOMIC_RELAXED);
            }
        }
    };

    for (int grp = 0; grp < n_groups; ++grp) {
        int sh_lo = grp;
        int sh_hi = grp + 1;
        int n_sh = sh_hi - sh_lo;
        std::vector<ShapeTable> tables((size_t)n_sh);
        for (int s_i = 0; s_i < n_sh; ++s_i) build_shape_table(sh_lo + s_i, tables[(size_t)s_i]);

        for (i64 t_lo = 0; t_lo < Nt; t_lo += T_CHUNK) {
            i64 t_hi = std::min(Nt, t_lo + T_CHUNK);
            const i16* kth_ptr = kth_thr.data();
            for (int t = 0; t < n_threads; ++t)
                for (int b = 0; b < N_BINS; ++b) twork[t].bins[b].clear();

            #ifdef _OPENMP
            #pragma omp parallel
            #endif
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                auto& tw = twork[tid];
                auto& tred = thr_tred[tid]; auto& taa_buf = thr_taa[tid];
                i32* seen_t = tw.seen_t.data();
                i16* best_s = tw.best_s.data();
                i32* best_qp = tw.best_qp.data();
                i32* best_tp = tw.best_tp.data();
                auto& touched = tw.touched;
                auto& hq = tw.hq;

                #ifdef _OPENMP
                #pragma omp for schedule(dynamic, 128)
                #endif
                for (i64 ti = t_lo; ti < t_hi; ++ti) {
                    i64 ts = t_offsets[ti], te = t_offsets[ti + 1];
                    int tlen = (int)(te - ts);
                    if (tlen < SHAPE7_SPAN[0]) continue;
                    const u8* tseq = t_aa_flat + ts;
                    tred.resize((size_t)tlen); taa_buf.resize((size_t)tlen);
                    for (int k = 0; k < tlen; ++k) { u8 c = tseq[k]; taa_buf[(size_t)k] = (c < 22u) ? c : (u8)21u; tred[(size_t)k] = aa_to_r11(c); }
                    const u8* tseq_c = taa_buf.data();
                    const u8* trp = tred.data();

                    for (int s_i = 0; s_i < n_sh; ++s_i) {
                        const int sh = sh_lo + s_i;
                        const int span = SHAPE7_SPAN[sh];
                        const int* off = SHAPE7_OFF[sh];
                        int lim = tlen - span + 1;
                        if (lim <= 0) continue;
                        const u32* off_arr = tables[(size_t)s_i].h_off.data();
                        const u64* hot_arr = tables[(size_t)s_i].h_hot.data();
                        const u32* spill_arr = use_spill ? tables[(size_t)s_i].h_spill.data() : nullptr;
                        const u64* bloom_arr = tables[(size_t)s_i].bloom.data();

                        hq.clear();
                        touched.clear();
                        tw.dused = 0u;
                        const i32 stamp = (i32)ti * 16 + sh;

                        for (int j = 0; j < lim; ++j) {
                            u32 key;
                            if (!extract_key_r11_w7(trp, j, sh, key)) continue;
                            u32 hv = mix_u32(key);
                            u32 bb = hv & BM;
                            u64 bm = (1ULL << (bb & 63u)) | (1ULL << ((hv >> 24) & 63u));
                            if ((bloom_arr[bb >> 6] & bm) != bm) continue;
                            u32 b = hv & HM;
                            __builtin_prefetch(off_arr + b, 0, 1);
                            hq.push_back({j, hv, b, 0});
                        }
                        size_t n_hq = 0;
                        for (size_t q = 0; q < hq.size(); ++q) {
                            u32 b = hq[q].s0;
                            u32 s0 = off_arr[b], s1 = off_arr[b + 1];
                            if (s0 == s1) continue;
                            __builtin_prefetch(hot_arr + s0, 0, 1);
                            hq[n_hq++] = {hq[q].j, hq[q].hv, s0, s1};
                        }
                        for (size_t q = 0; q < n_hq; ++q) {
                            if (q + 8 < n_hq) __builtin_prefetch(hot_arr + hq[q + 8].s0, 0, 1);
                            int j = hq[q].j;
                            u32 hv = hq[q].hv, s0 = hq[q].s0, s1 = hq[q].s1;
                            u64 tag_s = (u64)(hv >> HB) << TAG_SHIFT;
                            const int8_t* tb0 = b62_ord[tseq[j + off[0]]];
                            const int8_t* tb1 = b62_ord[tseq[j + off[1]]];
                            const int8_t* tb2 = b62_ord[tseq[j + off[2]]];
                            const int8_t* tb3 = b62_ord[tseq[j + off[3]]];
                            const int8_t* tb4 = b62_ord[tseq[j + off[4]]];
                            const int8_t* tb5 = b62_ord[tseq[j + off[5]]];
                            const int8_t* tb6 = b62_ord[tseq[j + off[6]]];
                            for (u32 e = s0; e < s1; ++e) {
                                u64 h = hot_arr[e];
                                if ((h & packed_tag_mask) != tag_s) continue;
                                u64 addr = h >> address_shift;
                                if (spill_arr) addr |= ((u64)spill_arr[e] << address_bits);
                                u32 fi = (u32)(addr >> pos_bits);
                                int fp = (int)(addr & pos_mask);
                                u64 fd = ((u64)fi << 32) | (u64)(u32)(fp - j + 0x40000000);
                                bool found = false;
                                DiagEntry* de = tw.lookup_or_insert(fd, stamp, j, diag_win, found);
                                if (found && de->end_tp >= 0 && j <= de->end_tp) {
                                    de->last_j = j;
                                    continue;
                                }
                                bool two_hit = found && ((j - de->last_j) <= diag_win);
                                de->last_j = j;
                                if (!two_hit) {
                                    int s7 = tb0[h & 3u] + tb1[(h >> 2) & 3u] + tb2[(h >> 4) & 3u]
                                           + tb3[(h >> 6) & 3u] + tb4[(h >> 8) & 3u] + tb5[(h >> 10) & 3u]
                                           + tb6[(h >> 12) & 3u];
                                    if (s7 < s7_single) continue;
                                }

                                u32 qi = (n_fr == 1) ? fi : (fi / 3u);
                                i64 fs = f_off[(size_t)fi];
                                int flen = (int)(f_off[(size_t)(fi + 1)] - fs);
                                int end_tp = j;
                                int sc = ungapped_xdrop_s1_end(
                                    f_aa.data() + fs, flen, fp,
                                    tseq_c, tlen, j, span, xdrop, b62_32, end_tp
                                );
                                if (end_tp > de->end_tp) de->end_tp = end_tp;
                                if (sc >= (int)kth_ptr[qi]) {
                                    i16 sc16 = (sc > 32767) ? (i16)32767 : (i16)sc;
                                    int orig_qp = (n_fr == 1) ? fp : ((int)(fi % 3u) + fp * 3);
                                    if (seen_t[qi] != stamp) {
                                        seen_t[qi] = stamp;
                                        best_s[qi] = sc16;
                                        best_qp[qi] = orig_qp;
                                        best_tp[qi] = j;
                                        touched.push_back(qi);
                                    } else if (sc16 > best_s[qi]
                                               || (sc16 == best_s[qi] && (orig_qp < best_qp[qi] || (orig_qp == best_qp[qi] && j < best_tp[qi])))) {
                                        best_s[qi] = sc16;
                                        best_qp[qi] = orig_qp;
                                        best_tp[qi] = j;
                                    }
                                }
                            }
                        }
                        for (u32 qi : touched) {
                            tw.bins[qi & (N_BINS - 1)].push_back({qi, {(i32)ti, best_s[qi], best_qp[qi], best_tp[qi]}});
                        }
                    }
                    if (tw.dtab.size() > 65536u) {
                        std::vector<DiagEntry>(512u, {0ULL, -1000000, -1, -1}).swap(tw.dtab);
                        tw.dmask = 511u;
                    }
                }
            }

            #ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 1)
            #endif
            for (int b = 0; b < N_BINS; ++b) {
                for (int t = 0; t < n_threads; ++t)
                    for (const auto& kv : twork[t].bins[b]) global_cands[kv.first].push_back(kv.second);
                for (i64 qi = b; qi < Nq; qi += N_BINS) {
                    auto& vec = global_cands[(size_t)qi];
                    if (vec.empty()) continue;
                    std::sort(vec.begin(), vec.end(), [](const Cand& x, const Cand& y) {
                        if (x.t_idx != y.t_idx) return x.t_idx < y.t_idx;
                        if (x.score != y.score) return x.score > y.score;
                        if (x.q_pos != y.q_pos) return x.q_pos < y.q_pos;
                        return x.t_pos < y.t_pos;
                    });
                    size_t w_u = 0;
                    for (size_t r_u = 0; r_u < vec.size(); ++r_u) {
                        if (w_u == 0 || vec[r_u].t_idx != vec[w_u - 1].t_idx) vec[w_u++] = vec[r_u];
                    }
                    vec.resize(w_u);
                    if ((int)vec.size() >= top_k) {
                        if ((int)vec.size() > top_k) {
                            std::nth_element(vec.begin(), vec.begin() + top_k, vec.end(), cmp_cand);
                            vec.resize((size_t)top_k);
                        }
                        i16 min_sc = vec[0].score;
                        for (int k = 1; k < top_k; ++k) if (vec[(size_t)k].score < min_sc) min_sc = vec[(size_t)k].score;
                        if (min_sc > kth_thr[(size_t)qi]) kth_thr[(size_t)qi] = min_sc;
                    }
                }
            }
        }
    }

    std::vector<i64> row_off((size_t)Nq + 1, 0);
    for (i64 qi = 0; qi < Nq; ++qi)
        row_off[(size_t)qi + 1] = row_off[(size_t)qi] + (i64)std::min(global_cands[(size_t)qi].size(), (size_t)top_k);

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 32)
    #endif
    for (i64 qi = 0; qi < Nq; ++qi) {
        auto& vec = global_cands[(size_t)qi];
        int cnt = (int)vec.size();
        if (cnt > top_k) {
            std::nth_element(vec.begin(), vec.begin() + top_k, vec.end(), cmp_cand);
            vec.resize((size_t)top_k);
            cnt = top_k;
        }
        std::sort(vec.begin(), vec.end(), cmp_cand);
        out_counts[qi] = cnt;
        i32* dst_t  = out_t_idx  + row_off[(size_t)qi];
        i16* dst_s  = out_scores + row_off[(size_t)qi];
        i32* dst_p  = out_qpos   + row_off[(size_t)qi];
        i32* dst_tp = out_tpos   + row_off[(size_t)qi];
        for (int k = 0; k < cnt; ++k) {
            dst_t[k]  = vec[(size_t)k].t_idx;
            dst_s[k]  = vec[(size_t)k].score;
            dst_p[k]  = vec[(size_t)k].q_pos;
            dst_tp[k] = vec[(size_t)k].t_pos;
        }
    }
}

extern "C" void fast_cpu_prefilter_r11_w7(
    i64 Nq, const i64* q_offsets, const u8* q_aa_flat, int q_stride,
    i64 Nt, const i64* t_offsets, const u8* t_aa_flat,
    int n_shapes, int min_ungap, int xdrop, int top_k, int diag_win,
    i32* out_t_idx, i16* out_scores, i32* out_qpos, i32* out_tpos, i32* out_counts
) {
    if (Nq <= 0 || Nt <= 0 || top_k <= 0) {
        if (out_counts && Nq > 0) std::memset(out_counts, 0, (size_t)Nq * sizeof(i32));
        return;
    }
    if (n_shapes < 1) n_shapes = 1;
    if (n_shapes > MAX_SHAPES_W7) n_shapes = MAX_SHAPES_W7;
    if (diag_win < 1) diag_win = 48;

    // Exact lossless byte-for-byte query deduplication (zero heuristics, 100% bit-exact!).
    // Collapses identical poly-G / adapter / duplicate reads into 1 canonical query before seeding!
    std::vector<u64> q_hash((size_t)Nq);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (i64 qi = 0; qi < Nq; ++qi) {
        const u8* p = q_aa_flat + q_offsets[qi];
        i64 len = q_offsets[qi + 1] - q_offsets[qi];
        u64 h = 14695981039346656037ULL ^ (u64)len;
        for (i64 k = 0; k < len; ++k) { h ^= (u64)p[k]; h *= 1099511628211ULL; }
        q_hash[(size_t)qi] = h;
    }
    // Open-addressed table mapping exact sequence bytes -> canonical unique index!
    size_t hcap = 16;
    while (hcap < (size_t)Nq * 2u) hcap <<= 1;
    size_t hmask = hcap - 1u;
    std::vector<i64> htab(hcap, -1);
    std::vector<i64> uniq_orig;
    uniq_orig.reserve((size_t)Nq);
    std::vector<i64> orig_to_uniq((size_t)Nq, 0);
    for (i64 qi = 0; qi < Nq; ++qi) {
        u64 h = q_hash[(size_t)qi];
        i64 qs = q_offsets[qi], ql = q_offsets[qi + 1] - qs;
        size_t sl = (size_t)h & hmask;
        i64 found_u = -1;
        while (htab[sl] >= 0) {
            i64 u_id = htab[sl];
            i64 o_id = uniq_orig[(size_t)u_id];
            if (q_hash[(size_t)o_id] == h) {
                i64 os = q_offsets[o_id], ol = q_offsets[o_id + 1] - os;
                if (ol == ql && (ql == 0 || std::memcmp(q_aa_flat + qs, q_aa_flat + os, (size_t)ql) == 0)) {
                    found_u = u_id;
                    break;
                }
            }
            sl = (sl + 1u) & hmask;
        }
        if (found_u >= 0) {
            orig_to_uniq[(size_t)qi] = found_u;
        } else {
            i64 u_id = (i64)uniq_orig.size();
            uniq_orig.push_back(qi);
            htab[sl] = u_id;
            orig_to_uniq[(size_t)qi] = u_id;
        }
    }
    const i64 Nq_u = (i64)uniq_orig.size();
    if (Nq_u == Nq) {
        _fast_cpu_prefilter_r11_w7_core(
            Nq, q_offsets, q_aa_flat, q_stride,
            Nt, t_offsets, t_aa_flat,
            n_shapes, min_ungap, xdrop, top_k, diag_win,
            out_t_idx, out_scores, out_qpos, out_tpos, out_counts
        );
        return;
    }

    // Build compact deduplicated query buffer, run exact core once, then scatter packed rows to all Nq queries!
    std::vector<i64> u_off((size_t)Nq_u + 1, 0);
    for (i64 ui = 0; ui < Nq_u; ++ui) {
        i64 oi = uniq_orig[(size_t)ui];
        u_off[(size_t)ui + 1] = u_off[(size_t)ui] + (q_offsets[oi + 1] - q_offsets[oi]);
    }
    std::vector<u8> u_aa((size_t)u_off[(size_t)Nq_u]);
    for (i64 ui = 0; ui < Nq_u; ++ui) {
        i64 oi = uniq_orig[(size_t)ui];
        i64 ql = q_offsets[oi + 1] - q_offsets[oi];
        if (ql > 0) std::memcpy(u_aa.data() + u_off[(size_t)ui], q_aa_flat + q_offsets[oi], (size_t)ql);
    }
    const size_t u_cap = (size_t)Nq_u * (size_t)top_k;
    std::vector<i32> u_ti(u_cap), u_qp(u_cap), u_tp(u_cap), u_cnt((size_t)Nq_u, 0);
    std::vector<i16> u_sc(u_cap);
    _fast_cpu_prefilter_r11_w7_core(
        Nq_u, u_off.data(), u_aa.data(), q_stride,
        Nt, t_offsets, t_aa_flat,
        n_shapes, min_ungap, xdrop, top_k, diag_win,
        u_ti.data(), u_sc.data(), u_qp.data(), u_tp.data(), u_cnt.data()
    );
    std::vector<i64> u_row_off((size_t)Nq_u + 1, 0);
    for (i64 ui = 0; ui < Nq_u; ++ui) u_row_off[(size_t)ui + 1] = u_row_off[(size_t)ui] + (i64)u_cnt[(size_t)ui];
    std::vector<i64> o_row_off((size_t)Nq + 1, 0);
    for (i64 qi = 0; qi < Nq; ++qi) {
        i32 c = u_cnt[(size_t)orig_to_uniq[(size_t)qi]];
        out_counts[qi] = c;
        o_row_off[(size_t)qi + 1] = o_row_off[(size_t)qi] + (i64)c;
    }
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (i64 qi = 0; qi < Nq; ++qi) {
        i64 ui = orig_to_uniq[(size_t)qi];
        i32 c = u_cnt[(size_t)ui];
        if (c > 0) {
            i64 s_o = u_row_off[(size_t)ui], d_o = o_row_off[(size_t)qi];
            std::memcpy(out_t_idx  + d_o, u_ti.data() + s_o, (size_t)c * sizeof(i32));
            std::memcpy(out_scores + d_o, u_sc.data() + s_o, (size_t)c * sizeof(i16));
            std::memcpy(out_qpos   + d_o, u_qp.data() + s_o, (size_t)c * sizeof(i32));
            std::memcpy(out_tpos   + d_o, u_tp.data() + s_o, (size_t)c * sizeof(i32));
        }
    }
}


// =============================================================================
// 3. Zero-Malloc Banded Diagonal Frameshift Gotoh SW & Banded Traceback
// =============================================================================
static inline i32 sw_b62_banded_buf(
    const u8* q, int Lq, int q_stride, const u8* t, int Lt,
    int anchor_qp, int anchor_tp, int half_band,
    int go, int ge, int fs, int stop_pen,
    std::vector<i32>& H_ring, std::vector<i32>& F_ring
) {
    if (Lq <= 0 || Lt <= 0) return 0;
    const int NEG = -1000000;
    const int step = q_stride;
    int i_lo = std::max(0, anchor_qp - (anchor_tp + half_band) * step - step);
    int i_hi = std::min(Lq - 1, anchor_qp + (Lt - 1 - anchor_tp + half_band) * step + step);
    if (i_lo > i_hi) return 0;

    size_t need = (size_t)5 * (size_t)Lt;
    if (H_ring.size() < need) { H_ring.resize(need, 0); F_ring.resize(need, NEG); }
    std::fill(H_ring.begin(), H_ring.begin() + need, 0);
    std::fill(F_ring.begin(), F_ring.begin() + need, NEG);
    int prev_jlo[5] = {0,0,0,0,0}, prev_jhi[5] = {-1,-1,-1,-1,-1};
    i32 best = 0;

    for (int i = i_lo; i <= i_hi; ++i) {
        int diff = i - anchor_qp;
        int jc = anchor_tp + ((diff >= 0) ? (diff / step) : ((diff - step + 1) / step));
        int jlo = std::max(0, jc - half_band);
        int jhi = std::min(Lt - 1, jc + half_band);
        int cur_slot = i % 5;
        i32* Hc = H_ring.data() + (size_t)cur_slot * (size_t)Lt;
        i32* Fc = F_ring.data() + (size_t)cur_slot * (size_t)Lt;
        if (prev_jlo[cur_slot] <= prev_jhi[cur_slot]) {
            for (int z = prev_jlo[cur_slot]; z <= prev_jhi[cur_slot]; ++z) { Hc[z] = 0; Fc[z] = NEG; }
        }
        prev_jlo[cur_slot] = jlo; prev_jhi[cur_slot] = jhi;
        if (jlo > jhi) continue;

        u8 qa = q[i];
        const int8_t* brow = (qa < 20) ? B62_I8[qa] : nullptr;
        const bool q_stop = (qa == 20);
        const bool has_step = (i - step >= i_lo);
        const bool has_m2 = (step == 3 && i - 2 >= i_lo);
        const bool has_m4 = (step == 3 && i - 4 >= i_lo);
        const i32* Hm_step = has_step ? (H_ring.data() + (size_t)((i - step) % 5) * (size_t)Lt) : nullptr;
        const i32* Fm_step = has_step ? (F_ring.data() + (size_t)((i - step) % 5) * (size_t)Lt) : nullptr;
        const i32* Hm2 = has_m2 ? (H_ring.data() + (size_t)((i - 2) % 5) * (size_t)Lt) : nullptr;
        const i32* Hm4 = has_m4 ? (H_ring.data() + (size_t)((i - 4) % 5) * (size_t)Lt) : nullptr;

        i32 E = NEG;
        i32 prev_h_step = (has_step && jlo > 0) ? Hm_step[jlo - 1] : 0;
        i32 prev_h2 = (has_m2 && jlo > 0) ? Hm2[jlo - 1] : 0;
        i32 prev_h4 = (has_m4 && jlo > 0) ? Hm4[jlo - 1] : 0;

        for (int j = jlo; j <= jhi; ++j) {
            u8 ta = t[j];
            int sub = (brow && ta < 20) ? (int)brow[ta] : ((q_stop || ta == 20) ? stop_pen : -1);
            i32 diag = prev_h_step + sub;
            if (Hm2) { i32 d2 = prev_h2 + sub - fs; if (d2 > diag) diag = d2; }
            if (Hm4) { i32 d4 = prev_h4 + sub - fs; if (d4 > diag) diag = d4; }
            i32 f_val = NEG;
            if (Hm_step) { i32 fo = Hm_step[j] - go, fe = Fm_step[j] - ge; f_val = (fo > fe) ? fo : fe; }
            Fc[j] = f_val;
            i32 h = diag;
            if (E > h) h = E;
            if (f_val > h) h = f_val;
            if (h < 0) h = 0;
            Hc[j] = h;
            if (h > best) best = h;
            i32 eo = h - go, ee = E - ge;
            E = (eo > ee) ? eo : ee;
            prev_h_step = Hm_step ? Hm_step[j] : 0;
            prev_h2 = Hm2 ? Hm2[j] : 0;
            prev_h4 = Hm4 ? Hm4[j] : 0;
        }
    }
    return best;
}

static inline i64 band_center(int i, int aq, int at, int step) {
    const i64 r = (i64)i - aq;
    return at + (r < 0 ? (r - step + 1) / step : r / step);
}

// Balance the active B rows with at most N/B restart states of K rows.
static inline int band_block_length(int n, int k) {
    return std::min(n, (int)std::ceil(std::sqrt((double)n * k)));
}

#if defined(PARALLAX_X86_RUNTIME_AVX2)
// Use a 16-bit lane only when every positive state and carry fits. A
// saturated answer is retried by the caller using the 32-bit recurrence.
static bool band_avx2_enabled(int step, int width, int go, int ge, int fs, int stop) {
    return (step == 1 || step == 3) && width >= 0 && width <= (INT32_MAX - 1) / 2 &&
           go >= 0 && ge >= 0 && fs >= 0 && std::max({go, ge, fs}) <= INT16_MAX &&
           std::min(go, ge) <= INT16_MAX / 15 && stop >= INT8_MIN && stop <= 0 &&
           cpu_supports_avx2_runtime();
}

struct BandScratch {
    static constexpr size_t cache_words = (size_t(1) << 20) / sizeof(i16);
    std::vector<i16> h, f;
    std::vector<u8> symbols;
};

// A symmetric 22 by 22 table has only 253 different entries. A byte
// therefore addresses its entire lower triangle, including stop and X.
struct CompactScores {
    alignas(64) u8 base[64]{}, values[256]{};

    template <class Scores> void pack(Scores score) {
        for (int i = 0; i < 22; ++i) {
            base[i] = i * (i + 1) / 2;
            for (int j = 0; j <= i; ++j) values[base[i] + j] = (u8)score(i, j);
        }
    }
#if defined(PARALLAX_X86_RUNTIME_AVX512)
    __attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline __m512i lookup(__m512i x, __m512i y) const {
        const __m512i off = _mm512_permutexvar_epi8(_mm512_max_epu8(x, y), _mm512_load_si512(base));
        const __m512i ix = _mm512_add_epi8(off, _mm512_min_epu8(x, y));
        const __m512i lo = _mm512_permutex2var_epi8(_mm512_load_si512(values), ix, _mm512_load_si512(values + 64));
        const __m512i hi =
            _mm512_permutex2var_epi8(_mm512_load_si512(values + 128), ix, _mm512_load_si512(values + 192));
        return _mm512_mask_blend_epi8(_mm512_movepi8_mask(ix), lo, hi);
    }
#endif
};

struct BandRows {
    int8_t table[22][32]{};
    CompactScores compact;
    explicit BandRows(int stop) {
        for (int a = 0; a < 22; ++a) {
            for (int b = 0; b < 22; ++b) {
                table[a][b] = (a < 20 && b < 20) ? B62_I8[a][b]
                            : (a == 20 || b == 20) ? (int8_t)stop : (int8_t)-1;
            }
        }
        compact.pack([this](int i, int j) { return table[i][j]; });
    }
};



// In a nonempty row, intersect the requested band with the column axis.
// Keep centers wide: a requested edge may itself be outside int32.
static inline int band_left(i64 center, int radius) {
    return (int)std::max<i64>(0, center - radius);
}

static inline int band_right(i64 center, int radius, int columns) {
    return (int)std::min<i64>(columns, center + radius + 1);
}

// A backward walk can cross a checkpoint in the middle of a north gap.
// Keep the predecessor score needed to open it; the first equality wins.
struct BandWalk {
    int i, j = -1, need = 0;
};

// Checkpointed row storage and full wave storage supply different score
// addresses, but use exactly the same predecessor tests and tie order.
template <typename Fetch>
static bool follow_band_path(const u8* q, const u8* t, const BandRows& scores, int step, int aq, int at, int band,
                             int go, int ge, int fs, int lo, int start, BandWalk& walk, i32* dst, Path* matched,
                             Fetch get) {
    int& i = walk.i;
    int& j = walk.j;
    while (i >= start && j >= 0) {
        const int v = get(i, j);
        if (walk.need) {
            if (!v || walk.need > INT16_MAX) return false;
            if (walk.need != v) {
                i -= step; ++dst[4]; walk.need += ge;
                continue;
            }
            walk.need = 0;
        }
        if (!v) { i = lo - 1; break; }
        dst[0] = i; dst[2] = j;
        const int sub = scores.table[std::min<int>(q[i], 21)][std::min<int>(t[j], 21)];
        int jump = 0;
        if (get(i - step, j - 1) + sub == v) jump = step;
        else if (step == 3 && i - 2 >= lo && get(i - 2, j - 1) + sub - fs == v) jump = 2;
        else if (step == 3 && i - 4 >= lo && get(i - 4, j - 1) + sub - fs == v) jump = 4;
        if (jump) {
            ++dst[4];
            if (matched) matched->push_back({i, t[j], (float)v});
            if (q[i] < 20 && q[i] == t[j]) ++dst[5]; else ++dst[6];
            if (jump != step) ++dst[8];
            i -= jump; --j;
            continue;
        }
        ++dst[7];
        int d = 1, need = v + go;
        const int k = j - band_left(band_center(i, aq, at, step), band);
        while (d <= k && need <= INT16_MAX && get(i, j - d) != need) {
            ++d; need += ge;
        }
        if (d <= k && need <= INT16_MAX) {
            j -= d; dst[4] += d;
        } else {
            i -= step; ++dst[4]; walk.need = v + go;
        }
    }
    return true;
}

static bool band_path_block(const u8* q, const u8* t, int lt, const BandRows& scores, int step, int aq, int at,
                            int band, int go, int ge, int fs, const i16* h, size_t pitch, int lo, int start,
                            int high, BandWalk& walk, i32* dst, Path* matched) {
    const int reach = step == 1 ? 1 : 4;
    const int origin = start - reach;
    int& i = walk.i;
    int& j = walk.j;
    if (j < 0) {
        // The earliest record row fixes the end. Scan it only once.
        const i64 c = band_center(i, aq, at, step);
        const int left = band_left(c, band), width = band_right(c, band, lt) - left;
        int k = 0;
        const i16* row = h + (size_t)(i - origin) * pitch;
        while (k < width && row[k] != high) ++k;
        if (k == width) return false;
        j = k + left;
        dst[1] = i;
        dst[3] = j;
        dst[9] = high;
    }
    auto get = [&](int r, int c) -> int {
        if (r < lo || c < 0 || c >= lt) return 0;
        const i64 center = band_center(r, aq, at, step);
        const int left = band_left(center, band);
        if (c < left || c >= band_right(center, band, lt)) return 0;
        return h[(size_t)(r - origin) * pitch + (c - left)];
    };
    return follow_band_path(q, t, scores, step, aq, at, band, go, ge, fs, lo, start, walk, dst, matched, get);
}

__attribute__((target("avx2")))
static inline i16 max_band_word(__m256i v) {
    __m128i x = _mm_max_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    x = _mm_sub_epi16(_mm_set1_epi16(INT16_MAX), x);
    return (i16)(INT16_MAX - _mm_extract_epi16(_mm_minpos_epu16(x), 0));
}

// In a word, X is the best non-horizontal score. The horizontal gap is
// a max-prefix of X[j]+j*D, D=min(go,ge), minus j*D+go-D. Setting the
// carry to the prior maximum minus 16*D advances it a complete word.
template <bool Trace, int Step>
__attribute__((target("avx2")))
static int sw_band_prefix(const u8* q, int lq, const u8* t, int lt, const BandRows& scores,
                          int aq, int at, int band, int go, int ge, int fs,
                          BandScratch& mem, i32* dst, Path* matched = nullptr) {
    // A valid anchor guarantees at least one nonempty row. Preserve the
    // original scalar behavior for out-of-grid anchors.
    if (lq <= 0 || lt <= 0) {
        if constexpr (Trace) std::fill_n(dst, 10, 0);
        return 0;
    }
    if ((unsigned)aq >= (unsigned)lq || (unsigned)at >= (unsigned)lt) return INT16_MAX;
    const int lo = (int)std::max<i64>(0, aq - ((i64)at + band) * Step);
    const int hi = (int)std::min<i64>(lq - 1, aq + ((i64)lt - at + band) * Step - 1);
    const i64 c0 = band_center(lo, aq, at, Step);
    const i64 c1 = band_center(hi, aq, at, Step);
    // The center visits each integer in [c0,c1]. The widest clipped row
    // occurs at the one nearest the middle column (possibly a plateau).
    const i64 mid = std::clamp<i64>((lt - 1) / 2, c0, c1);
    const int widest = band_right(mid, band, lt) - band_left(mid, band);
    const size_t rounded = ((size_t)widest + 15) & ~(size_t)15;
    const size_t pitch = rounded + 2;
    constexpr int reach = Step == 1 ? 1 : 4;
    constexpr int state = reach + Step;
    const int rows = hi - lo + 1;
    // Keep a complete small H table to avoid replaying the winning path.
    // For larger matrices keep the exact square-root checkpoint scheme.
    const size_t cache_words = BandScratch::cache_words;
    const int tile = Trace && size_t(rows) > cache_words / pitch ? band_block_length(rows, state) : rows;
    const size_t live = (Trace ? (size_t)tile : 1) + reach;
    const size_t height = live + (size_t)((rows - 1) / tile) * state;
    if (height > mem.h.max_size() / pitch) return INT16_MAX;
    if (mem.h.size() < height * pitch) mem.h.resize(height * pitch);
    if (mem.f.size() < Step * pitch) mem.f.resize(Step * pitch);
    std::fill_n(mem.h.data(), reach * pitch, (i16)0);
    std::fill_n(mem.f.data(), Step * pitch, (i16)0);
    // For each row we read complete words from the row's first column.
    // No word ever ends more than fifteen cells past the last valid one.
    const int first = band_left(c0, band), last = band_left(c1, band);
    const size_t n = std::min((size_t)(last - first) + rounded,
                              (size_t)(band_right(c1, band, lt) - first) + 15);
    if (mem.symbols.size() < n) mem.symbols.resize(n);
    const int limit = (int)std::min(n, (size_t)(lt - first));
    for (int a = 0; a < limit; ++a) mem.symbols[a] = std::min<u8>(t[first + a], 21);
    std::fill_n(mem.symbols.data() + limit, n - limit, (u8)21);

    const int d = std::min(go, ge);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i vgo = _mm256_set1_epi16((i16)go), vge = _mm256_set1_epi16((i16)ge);
    const __m256i vfs = _mm256_set1_epi16((i16)fs);
    const __m256i span = _mm256_set1_epi16((i16)(16 * d));
    const __m256i seq = _mm256_setr_epi16(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const __m256i rise = _mm256_mullo_epi16(seq, _mm256_set1_epi16((i16)d));
    const __m256i fall = _mm256_add_epi16(rise, _mm256_set1_epi16((i16)(go - d)));
    __m256i total = zero;
    int best = 0, end = lo;
    int start = lo, stop = hi;
    bool reverse = false;
    BandWalk walk{lo};
    for (;;) {
        const int last_row = start + std::min(stop - start, tile - 1);
        i64 center = band_center(start, aq, at, Step);
        int phase = (int)((i64)start - aq - (center - at) * Step);
        for (int i = start; i <= last_row; ++i) {
            const int r = i - lo;
            const int left = band_left(center, band);
            const int width = band_right(center, band, lt) - left;
            const size_t padded = ((size_t)width + 15) & ~(size_t)15;
            const int tail = width - (int)(padded - 16);
            const __m256i valid = _mm256_cmpgt_epi16(_mm256_set1_epi16((i16)tail), seq);
            const u8* sym = mem.symbols.data() + (left - first);
            const size_t index = (size_t)(i - start) + reach;
            i16* row = mem.h.data() + 1;
            i16* h = row + (Trace ? index : index % live) * pitch;
            // At the same column, a parent lies at offset k plus the
            // increase in clipped left edge. A diagonal is one slot back.
            const int advance = left > 0;
            const i16* incoming = row + (Trace ? index - Step : (index - Step) % live) * pitch + advance - 1;
            const i16* minus2 = nullptr;
            const i16* minus4 = nullptr;
            if constexpr (Step == 3) {
                const int d2 = std::min(left, (int)(phase < 2));
                const int d4 = std::min(left, 1 + (phase == 0));
                minus2 = row + (Trace ? index - 2 : (index - 2) % live) * pitch + d2 - 1;
                minus4 = row + (Trace ? index - 4 : (index - 4) % live) * pitch + d4 - 1;
            }
            i16* f = mem.f.data() + 1 + ((size_t)r % Step) * pitch;
            const int8_t* tbl = scores.table[std::min<u8>(q[i], 21)];
            const __m128i low = _mm_loadu_si128((const __m128i*)tbl);
            const __m128i above = _mm_loadu_si128((const __m128i*)(tbl + 16));
            __m256i carry = zero, peak = zero;
            for (size_t j = 0; j < padded; j += 16) {
                __m128i ids = _mm_loadu_si128((const __m128i*)(sym + j));
                __m128i in_high = _mm_cmpgt_epi8(ids, _mm_set1_epi8(15));
                __m128i sub = _mm_blendv_epi8(_mm_shuffle_epi8(low, ids), _mm_shuffle_epi8(above, ids), in_high);
                __m256i dir = _mm256_loadu_si256((const __m256i*)(incoming + j));
                if constexpr (Step == 3) {
                    __m256i a = _mm256_loadu_si256((const __m256i*)(minus2 + j));
                    __m256i b = _mm256_loadu_si256((const __m256i*)(minus4 + j));
                    dir = _mm256_max_epi16(dir, _mm256_sub_epi16(_mm256_max_epi16(a, b), vfs));
                }
                __m256i diag = _mm256_adds_epi16(dir, _mm256_cvtepi8_epi16(sub));
                __m256i ph = _mm256_loadu_si256((const __m256i*)(incoming + j + 1));
                __m256i pf = _mm256_loadu_si256((const __m256i*)(f + j + advance));
                __m256i ver = _mm256_max_epi16(_mm256_subs_epu16(ph, vgo), _mm256_subs_epu16(pf, vge));
                __m256i x = _mm256_max_epi16(diag, ver);
                __m256i u = _mm256_add_epi16(x, rise);
                u = _mm256_max_epu16(u, _mm256_slli_si256(u, 2));
                u = _mm256_max_epu16(u, _mm256_slli_si256(u, 4));
                u = _mm256_max_epu16(u, _mm256_slli_si256(u, 8));
                __m256i a = _mm256_shufflehi_epi16(u, 255);
                __m256i b = _mm256_permute4x64_epi64(a, _MM_SHUFFLE(1,1,0,0));
                // Only lanes 8..15 receive the prefix over lanes 0..7.
                u = _mm256_max_epu16(u, _mm256_blend_epi32(zero, b, 0xf0));
                u = _mm256_max_epu16(u, carry);
                __m256i hh = _mm256_max_epi16(x, _mm256_subs_epu16(u, fall));
                carry = _mm256_subs_epu16(_mm256_permute4x64_epi64(_mm256_shufflehi_epi16(u, 255), 255), span);
                if (j + 16 == padded) {
                    hh = _mm256_and_si256(hh, valid);
                    ver = _mm256_and_si256(ver, valid);
                }
                _mm256_storeu_si256((__m256i*)(h + j), hh);
                _mm256_storeu_si256((__m256i*)(f + j), ver);
                peak = _mm256_max_epi16(peak, hh);
            }
            // A valid cell can reach one slot past either parent edge.
            // Set the F guard only after its previous row has been read.
            h[-1] = h[width] = f[width] = 0;
            if (++phase == Step) { phase = 0; ++center; }
            if constexpr (Trace) {
                const int m = max_band_word(peak);
                if (m > best) { best = m; end = i; }
            } else total = _mm256_max_epi16(total, peak);
        }
        if constexpr (!Trace) return max_band_word(total);
        if (!reverse) {
            if (best == INT16_MAX) return best;
            if (last_row < hi) {
                // A full block ends here. The gap ring is indexed globally.
                const size_t slot = (size_t)((start - lo) / tile);
                i16* save = mem.h.data() + (live + slot * state) * pitch;
                std::copy_n(mem.h.data() + (size_t)tile * pitch, reach * pitch, save);
                std::copy_n(mem.f.data(), Step * pitch, save + reach * pitch);
                std::copy_n(save, reach * pitch, mem.h.data());
                start = last_row + 1;
                continue;
            }
            std::fill_n(dst, 10, 0);
            if (!best) return 0;
            walk.i = end; reverse = true;
        }
        if (walk.i >= start) {
            if (!band_path_block(q, t, lt, scores, Step, aq, at, band, go, ge, fs,
                                 mem.h.data() + 1, pitch, lo, start, best, walk, dst, matched)) return INT16_MAX;
            if (walk.i < lo || walk.j < 0) return walk.need ? INT16_MAX : best;
        }
        // Only the live block has been discarded. Restore its exact initial
        // state and replay up to the next required row, never past it.
        const int slot = (walk.i - lo) / tile;
        start = lo + slot * tile;
        stop = walk.i;
        if (slot == 0) {
            std::fill_n(mem.h.data(), reach * pitch, (i16)0);
            std::fill_n(mem.f.data(), Step * pitch, (i16)0);
        } else {
            const i16* save = mem.h.data() + (live + (size_t)(slot - 1) * state) * pitch;
            std::copy_n(save, reach * pitch, mem.h.data());
            std::copy_n(save + reach * pitch, Step * pitch, mem.f.data());
        }
    }
}
#endif

#if defined(PARALLAX_X86_RUNTIME_AVX512)
static inline bool has_byte_permute() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vbmi");
}

// A band coordinate c = j - i + aq - at + radius has constant
// width. A sweep s = 2*(i-lo) + c has independent cells: diagonal
// parents live at s-2; both affine gaps use only s-1. Lane k holds
// c=2*k+(s&1). Retain the earliest record in each lane and reduce by
// (score, -row, -column) to restore the original endpoint order.
__attribute__((target("avx512f,avx512bw,avx512vbmi"))) static int
trace_wave(const u8* q, int lq, const u8* t, int lt, const BandRows& scores, int aq, int at, int band, int go,
           int ge, BandScratch& mem, i32* dst, Path* matched) {
    if ((unsigned)aq >= (unsigned)lq || (unsigned)at >= (unsigned)lt) return INT16_MAX;
    const int lo = (int)std::max<i64>(0, (i64)aq - at - band);
    const int hi = (int)std::min<i64>(lq - 1, (i64)aq + lt - 1 - at + band);
    const int n = hi - lo + 1;
    const i64 waves = 2LL * (n + (i64)band) - 1;
    const i64 words = waves * 64;
    // The row-wise kernel already checkpoints longer paths under this
    // memory budget. A wave number must also fit in the 16-bit endpoint.
    if ((u64)words > BandScratch::cache_words || waves > INT16_MAX) return INT16_MAX;
    if ((i64)mem.h.size() < words) mem.h.resize(words);
    const int j0 = lo - aq + at - band;
    const int len = n + band + 64;
    if ((int)mem.symbols.size() < len * 2) mem.symbols.resize(len * 2);
    u8* qs = mem.symbols.data();
    u8* ts = qs + len;
    std::fill_n(qs, len * 2, (u8)255);
    for (int i = 0; i < n; ++i) qs[i + band] = std::min<u8>(21, q[hi - i]);
    const int start = std::max(0, -j0);
    const int limit = (int)std::min<i64>(len, (i64)lt - j0);
    for (int j = start; j < limit; ++j) ts[j] = std::min<u8>(21, t[j + j0]);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i open = _mm512_set1_epi16((i16)go), extend = _mm512_set1_epi16((i16)ge);
    const __m512i seq = _mm512_setr_epi32(0x00010000, 0x00030002, 0x00050004, 0x00070006, 0x00090008, 0x000b000a,
                                          0x000d000c, 0x000f000e, 0x00110010, 0x00130012, 0x00150014, 0x00170016,
                                          0x00190018, 0x001b001a, 0x001d001c, 0x001f001e);
    const __m512i back = _mm512_add_epi16(seq, _mm512_set1_epi16(31));
    const __m512i next = _mm512_add_epi16(seq, _mm512_set1_epi16(1));
    __m512i h0[2]{zero, zero}, h1[2]{zero, zero}, e[2]{zero, zero}, f[2]{zero, zero};
    __m512i hit[2]{zero, zero}, place[2]{zero, zero};
    const u64 mask = UINT64_MAX >> (63 - band);
    for (int s = 0; s < waves; ++s) {
        const __m512i x = _mm512_loadu_si512(qs + n - 1 + band - (s >> 1));
        const __m512i y = _mm512_loadu_si512(ts + ((s + 1) >> 1));
        const __m512i high = _mm512_max_epu8(x, y);
        const u64 live = _mm512_cmpneq_epi8_mask(high, _mm512_set1_epi8(-1)) & (mask >> (s & 1));
        const __m512i sub = scores.compact.lookup(x, y);
        if (s & 1) {
            f[0] = _mm512_permutex2var_epi16(f[0], next, f[1]);
            f[1] = _mm512_maskz_permutexvar_epi16(0x7fffffff, next, f[1]);
        } else {
            e[1] = _mm512_permutex2var_epi16(e[0], back, e[1]);
            e[0] = _mm512_maskz_permutexvar_epi16(0xfffffffe, back, e[0]);
        }
        const __m256i halves[2]{_mm512_maskz_extracti64x4_epi64(15, sub, 0),
                                _mm512_maskz_extracti64x4_epi64(15, sub, 1)};
        for (int part = 0; part < 2; ++part) {
            const __mmask32 valid = (__mmask32)(live >> (32 * part));
            const __m512i diag = _mm512_adds_epi16(h0[part], _mm512_maskz_cvtepi8_epi16(0xffffffff, halves[part]));
            const __m512i h = _mm512_maskz_max_epi16(valid, diag, _mm512_max_epi16(e[part], f[part]));
            _mm512_storeu_si512(mem.h.data() + 64 * s + part * 32, h);
            const __m512i op = _mm512_subs_epu16(h, open);
            e[part] = _mm512_maskz_max_epi16(valid, op, _mm512_subs_epu16(e[part], extend));
            f[part] = _mm512_maskz_max_epi16(valid, op, _mm512_subs_epu16(f[part], extend));
            place[part] = _mm512_mask_set1_epi16(place[part], _mm512_cmpgt_epi16_mask(h, hit[part]), (i16)s);
            hit[part] = _mm512_max_epi16(hit[part], h);
            h0[part] = h1[part];
            h1[part] = h;
        }
    }
    i16 top[64], index[64];
    for (int p = 0; p < 2; ++p) {
        _mm512_storeu_si512(top + 32 * p, hit[p]);
        _mm512_storeu_si512(index + 32 * p, place[p]);
    }
    int best = 0, i = 0, j = 0;
    for (int k = 0; k <= band; ++k) {
        const int s = index[k];
        if (!top[k] || top[k] < best) continue;
        const int r = lo + (s >> 1) - k;
        const int col = j0 + ((s + 1) >> 1) + k;
        if (top[k] > best || r < i || (r == i && col < j)) {
            best = top[k];
            i = r;
            j = col;
        }
    }
    if (best >= INT16_MAX) return INT16_MAX;
    std::fill_n(dst, 10, 0);
    if (!best) return 0;
    dst[1] = i;
    dst[3] = j;
    dst[9] = best;
    auto get = [&](int r, int col) -> int {
        if (r < lo || col < 0) return 0;
        const int v = (int)((i64)col - r + aq - at + band);
        if ((unsigned)v > (unsigned)(2 * band)) return 0;
        return mem.h[(2 * (r - lo) + v) * 64 + (v >> 1)];
    };
    BandWalk walk{i, j};
    if (!follow_band_path(q, t, scores, 1, aq, at, band, go, ge, 0, lo, lo, walk, dst, matched, get) || walk.need)
        return INT16_MAX;
    return best;
}
#endif

extern "C" void fast_cpu_sw_b62_banded_batch(
    i64 P, const i32* pair_q, const i32* pair_t, const i32* pair_qpos, const i32* pair_tpos,
    const i64* q_offsets, const u8* q_aa_flat, int q_stride,
    const i64* t_offsets, const u8* t_aa_flat,
    int half_band, int go, int ge, int fs, int stop_pen, float* out_nats
) {
    if (P <= 0) return;
    constexpr float HALFBIT_TO_NAT = 0.34657359027997264f;
#if defined(PARALLAX_X86_RUNTIME_AVX2)
    const bool vectorized = band_avx2_enabled(q_stride, half_band, go, ge, fs, stop_pen);
    const BandRows scores(vectorized ? stop_pen : 0);
#endif
    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    {
#if defined(PARALLAX_X86_RUNTIME_AVX2)
        BandScratch mem;
#endif
        std::vector<i32> H_ring, F_ring;
        #ifdef _OPENMP
        #pragma omp for schedule(dynamic, 32)
        #endif
        for (i64 k = 0; k < P; ++k) {
            i32 qi = pair_q[k], ti = pair_t[k];
#if defined(PARALLAX_X86_RUNTIME_AVX2)
            if (vectorized) {
                const u8* q = q_aa_flat + q_offsets[qi];
                const u8* t = t_aa_flat + t_offsets[ti];
                const int nq = (int)(q_offsets[qi + 1] - q_offsets[qi]);
                const int nt = (int)(t_offsets[ti + 1] - t_offsets[ti]);
                const int aq = pair_qpos[k], at = pair_tpos[k];
                const int v = q_stride == 3
                    ? sw_band_prefix<false, 3>(q, nq, t, nt, scores, aq, at, half_band, go, ge, fs, mem, nullptr)
                    : sw_band_prefix<false, 1>(q, nq, t, nt, scores, aq, at, half_band, go, ge, fs, mem, nullptr);
                if (v < INT16_MAX) { out_nats[k] = (float)v * HALFBIT_TO_NAT; continue; }
            }
#endif
            i32 sc = sw_b62_banded_buf(
                q_aa_flat + q_offsets[qi], (int)(q_offsets[qi + 1] - q_offsets[qi]), q_stride,
                t_aa_flat + t_offsets[ti], (int)(t_offsets[ti + 1] - t_offsets[ti]),
                (int)pair_qpos[k], (int)pair_tpos[k], half_band,
                go, ge, fs, stop_pen, H_ring, F_ring
            );
            out_nats[k] = (float)sc * HALFBIT_TO_NAT;
        }
    }
}

// Trace a row from either a packed output batch or the temporary profile of a
// single query. Each thread owns its scratch space. Record only paired columns.
struct TraceOne {
    const i64* q_offsets;
    const u8* q_aa_flat;
    const i64* t_offsets;
    const u8* t_aa_flat;
    const int q_stride, half_band, go, ge, fs, stop_pen;
#if defined(PARALLAX_X86_RUNTIME_AVX2)
    const bool avx2_ok = band_avx2_enabled(q_stride, 0, go, ge, fs, stop_pen);
    const BandRows scores{avx2_ok ? stop_pen : 0};
#if defined(PARALLAX_X86_RUNTIME_AVX512)
    // There are at most 64 live cells on each anti-diagonal; gated per-pair on cur_band < 64.
    const bool wave_ok = avx2_ok && q_stride == 1 && has_byte_permute();
#endif
    BandScratch mem{};
#endif
    std::vector<u8> tr{};
    std::vector<i32> H_ring{}, F_ring{}, ckpt_hf{};

    void operator()(i32 qi, i32 ti, int aqp, int atp, i32* dst, Path* matched = nullptr, int pair_band = -2,
                    std::vector<char>* out_q_rev = nullptr, std::vector<char>* out_t_rev = nullptr,
                    std::vector<u8>* out_ops_rev = nullptr) {
        static constexpr char AA_LUT[22] = {
            'A','C','D','E','F','G','H','I','K','L','M','N','P','Q','R','S','T','V','W','Y','*','X'
        };
        const bool want_str = (out_q_rev != nullptr && out_t_rev != nullptr);
        const int step = q_stride;
        const u8* q = q_aa_flat + q_offsets[qi];
        const int Lq = (int)(q_offsets[qi + 1] - q_offsets[qi]);
        const u8* t = t_aa_flat + t_offsets[ti];
        const int Lt = (int)(t_offsets[ti + 1] - t_offsets[ti]);
        if (Lq <= 0 || Lt <= 0) { std::fill_n(dst, 10, 0); return; }

        int cur_band = (pair_band >= -1) ? pair_band : half_band;
        if (cur_band < 0) cur_band = std::max(Lq / step + 1, Lt);

#if defined(PARALLAX_X86_RUNTIME_AVX512)
        if (!want_str && wave_ok && cur_band >= 0 && cur_band < 64) {
            const int v = trace_wave(q, Lq, t, Lt, scores, aqp, atp, cur_band, go, ge, mem, dst, matched);
            if (v < INT16_MAX) return;
            if (matched) matched->clear();
        }
#endif
#if defined(PARALLAX_X86_RUNTIME_AVX2)
        if (!want_str && avx2_ok && cur_band <= (INT32_MAX - 1) / 4) {
            const int v = step == 3
                ? sw_band_prefix<true, 3>(q, Lq, t, Lt, scores, aqp, atp, cur_band, go, ge, fs, mem, dst, matched)
                : sw_band_prefix<true, 1>(q, Lq, t, Lt, scores, aqp, atp, cur_band, go, ge, fs, mem, dst, matched);
            if (v < INT16_MAX) return;
            if (matched) matched->clear();
        }
#endif
        // 32-bit scalar path (ARM64/non-AVX2 and INT16_MAX saturation on Titin L=10k..35k+)
        // with 2-pass sqrt(n_rows) Griewank row-tile checkpointing -> O(sqrt(N) * BW) RAM.
        const int NEG = -100000000;
        const int BW = (int)std::min<i64>((i64)INT32_MAX / 2, 2LL * cur_band + 1LL);
        const int i_lo = (int)std::max<i64>(0, (i64)aqp - ((i64)atp + cur_band) * step - step);
        const int i_hi = (int)std::min<i64>(Lq - 1, (i64)aqp + ((i64)Lt - 1 - atp + cur_band) * step + step);
        const int n_rows = i_hi - i_lo + 1;
        if (n_rows <= 0) { std::fill_n(dst, 10, 0); return; }

        const size_t need_rf = (size_t)5 * (size_t)Lt;
        const size_t slot_w = (size_t)std::min(Lt, BW);
        const size_t ck_stride = 10 + (size_t)10 * slot_w;
        if (H_ring.size() < need_rf) { H_ring.assign(need_rf, 0); F_ring.assign(need_rf, NEG); }
        else { std::fill(H_ring.begin(), H_ring.begin() + need_rf, 0); std::fill(F_ring.begin(), F_ring.begin() + need_rf, NEG); }

        const size_t dense_bytes = (size_t)n_rows * (size_t)BW;
        const int tile_rows = (dense_bytes > (size_t(1) << 20)) ? band_block_length(n_rows, 40) : n_rows;
        const int n_tiles = (n_rows + tile_rows - 1) / tile_rows;
        const size_t tr_bytes = (size_t)tile_rows * (size_t)BW;
        if (tr.size() < tr_bytes) tr.resize(tr_bytes, 0);
        if (n_tiles > 1) {
            const size_t ck_len = (size_t)(n_tiles - 1) * ck_stride;
            if (ckpt_hf.size() < ck_len) ckpt_hf.resize(ck_len);
        }

        int prev_jlo[5] = {0, 0, 0, 0, 0}, prev_jhi[5] = {-1, -1, -1, -1, -1};
        auto reset_ring = [&]() {
            for (int s_i = 0; s_i < 5; ++s_i) {
                if (prev_jlo[s_i] <= prev_jhi[s_i]) {
                    i32* Hs = H_ring.data() + (size_t)s_i * (size_t)Lt;
                    i32* Fs = F_ring.data() + (size_t)s_i * (size_t)Lt;
                    std::fill(Hs + prev_jlo[s_i], Hs + prev_jhi[s_i] + 1, 0);
                    std::fill(Fs + prev_jlo[s_i], Fs + prev_jhi[s_i] + 1, NEG);
                    prev_jlo[s_i] = 0; prev_jhi[s_i] = -1;
                }
            }
        };
        auto save_ckpt = [&](i32* sv) {
            for (int s_i = 0; s_i < 5; ++s_i) {
                sv[2 * s_i] = prev_jlo[s_i];
                sv[2 * s_i + 1] = prev_jhi[s_i];
                if (prev_jlo[s_i] <= prev_jhi[s_i]) {
                    const size_t off_s = 10 + (size_t)s_i * slot_w;
                    const size_t cnt_s = (size_t)(prev_jhi[s_i] - prev_jlo[s_i] + 1);
                    std::copy_n(H_ring.data() + (size_t)s_i * (size_t)Lt + prev_jlo[s_i], cnt_s, sv + off_s);
                    std::copy_n(F_ring.data() + (size_t)s_i * (size_t)Lt + prev_jlo[s_i], cnt_s, sv + 5 * slot_w + off_s);
                }
            }
        };
        auto load_ckpt = [&](const i32* sv) {
            reset_ring();
            for (int s_i = 0; s_i < 5; ++s_i) {
                prev_jlo[s_i] = sv[2 * s_i];
                prev_jhi[s_i] = sv[2 * s_i + 1];
                if (prev_jlo[s_i] <= prev_jhi[s_i]) {
                    const size_t off_s = 10 + (size_t)s_i * slot_w;
                    const size_t cnt_s = (size_t)(prev_jhi[s_i] - prev_jlo[s_i] + 1);
                    std::copy_n(sv + off_s, cnt_s, H_ring.data() + (size_t)s_i * (size_t)Lt + prev_jlo[s_i]);
                    std::copy_n(sv + 5 * slot_w + off_s, cnt_s, F_ring.data() + (size_t)s_i * (size_t)Lt + prev_jlo[s_i]);
                }
            }
        };
        auto run_row_range = [&](int r_start, int r_end, bool record_tr, i32& best_out, int& bi_out, int& bj_out) {
            for (int i = r_start; i <= r_end; ++i) {
                const i64 jc = band_center(i, aqp, atp, step);
                const i64 j0_band = jc - cur_band;
                const int jlo = (int)std::max<i64>(0, j0_band);
                const int jhi = (int)std::min<i64>(Lt - 1, jc + cur_band);
                const int cur_slot = i % 5;
                i32* Hc = H_ring.data() + (size_t)cur_slot * (size_t)Lt;
                i32* Fc = F_ring.data() + (size_t)cur_slot * (size_t)Lt;
                if (prev_jlo[cur_slot] <= prev_jhi[cur_slot]) {
                    std::fill(Hc + prev_jlo[cur_slot], Hc + prev_jhi[cur_slot] + 1, 0);
                    std::fill(Fc + prev_jlo[cur_slot], Fc + prev_jhi[cur_slot] + 1, NEG);
                }
                prev_jlo[cur_slot] = jlo; prev_jhi[cur_slot] = jhi;
                if (jlo > jhi) continue;

                const u8 qa = q[i];
                const int8_t* brow = (qa < 20) ? B62_I8[qa] : nullptr;
                const bool q_stop = (qa == 20);
                const bool has_step = (i - step >= i_lo);
                const bool has_m2 = (step == 3 && i - 2 >= i_lo);
                const bool has_m4 = (step == 3 && i - 4 >= i_lo);
                const i32* Hm_step = has_step ? (H_ring.data() + (size_t)((i - step) % 5) * (size_t)Lt) : nullptr;
                const i32* Fm_step = has_step ? (F_ring.data() + (size_t)((i - step) % 5) * (size_t)Lt) : nullptr;
                const i32* Hm2 = has_m2 ? (H_ring.data() + (size_t)((i - 2) % 5) * (size_t)Lt) : nullptr;
                const i32* Hm4 = has_m4 ? (H_ring.data() + (size_t)((i - 4) % 5) * (size_t)Lt) : nullptr;
                u8* trow = record_tr ? (tr.data() + (size_t)(i - r_start) * (size_t)BW) : nullptr;
                if (trow) std::memset(trow, 0, (size_t)BW);

                i32 E = NEG; u8 e_ext = 0;
                i32 prev_h_step = (has_step && jlo > 0) ? Hm_step[jlo - 1] : 0;
                i32 prev_h2 = (has_m2 && jlo > 0) ? Hm2[jlo - 1] : 0;
                i32 prev_h4 = (has_m4 && jlo > 0) ? Hm4[jlo - 1] : 0;

                for (int j = jlo; j <= jhi; ++j) {
                    const u8 ta = t[j];
                    const int sub = (brow && ta < 20) ? (int)brow[ta] : ((q_stop || ta == 20) ? stop_pen : -1);
                    i32 diag = prev_h_step + sub; u8 d_code = 1;
                    if (Hm2) { i32 d2 = prev_h2 + sub - fs; if (d2 > diag) { diag = d2; d_code = 2; } }
                    if (Hm4) { i32 d4 = prev_h4 + sub - fs; if (d4 > diag) { diag = d4; d_code = 3; } }
                    i32 f_val = NEG; u8 f_ext = 0;
                    if (Hm_step) {
                        i32 fo = Hm_step[j] - go, fe = Fm_step[j] - ge;
                        if (fe > fo) { f_val = fe; f_ext = 1; } else { f_val = fo; f_ext = 0; }
                    }
                    Fc[j] = f_val;
                    i32 h = 0; u8 h_code = 0;
                    if (diag > h) { h = diag; h_code = d_code; }
                    if (E > h) { h = E; h_code = 4; }
                    if (f_val > h) { h = f_val; h_code = 5; }
                    Hc[j] = h;
                    if (trow) trow[(size_t)(j - j0_band)] = (u8)(h_code | (e_ext << 3) | (f_ext << 4));
                    if (h > best_out) { best_out = h; bi_out = i; bj_out = j; }
                    i32 eo = h - go, ee = E - ge;
                    if (ee > eo) { E = ee; e_ext = 1; } else { E = eo; e_ext = 0; }
                    prev_h_step = Hm_step ? Hm_step[j] : 0;
                    prev_h2 = Hm2 ? Hm2[j] : 0;
                    prev_h4 = Hm4 ? Hm4[j] : 0;
                }
            }
        };

        i32 best = 0; int bi = i_lo, bj = 0;
        if (n_tiles <= 1) {
            run_row_range(i_lo, i_hi, true, best, bi, bj);
        } else {
            for (int ti_blk = 0; ti_blk < n_tiles; ++ti_blk) {
                const int rs = i_lo + ti_blk * tile_rows;
                const int re = std::min(i_hi, rs + tile_rows - 1);
                run_row_range(rs, re, ti_blk == n_tiles - 1, best, bi, bj);
                if (ti_blk < n_tiles - 1) save_ckpt(ckpt_hf.data() + (size_t)ti_blk * ck_stride);
            }
        }
        if (best <= 0) { std::fill_n(dst, 10, 0); return; }

        int ci = bi, cj = bj;
        int q_start = ci, t_start = cj;
        int alen = 0, n_id = 0, n_mis = 0, n_go = 0, n_fs = 0;
        int mode = 0;
        int cur_tile = (n_tiles <= 1) ? 0 : ((ci - i_lo) / tile_rows);
        int tile_lo = (n_tiles <= 1) ? i_lo : (i_lo + cur_tile * tile_rows);
        if (n_tiles > 1 && cur_tile < n_tiles - 1) {
            if (cur_tile == 0) reset_ring();
            else load_ckpt(ckpt_hf.data() + (size_t)(cur_tile - 1) * ck_stride);
            i32 dm_b = 0; int dm_i = 0, dm_j = 0;
            run_row_range(tile_lo, std::min(i_hi, tile_lo + tile_rows - 1), true, dm_b, dm_i, dm_j);
        }

        i32 v_cur = best;
        while (ci >= i_lo && cj >= 0) {
            if (n_tiles > 1 && ci < tile_lo) {
                cur_tile = (ci - i_lo) / tile_rows;
                tile_lo = i_lo + cur_tile * tile_rows;
                if (cur_tile == 0) reset_ring();
                else load_ckpt(ckpt_hf.data() + (size_t)(cur_tile - 1) * ck_stride);
                i32 dm_b = 0; int dm_i = 0, dm_j = 0;
                run_row_range(tile_lo, std::min(i_hi, tile_lo + tile_rows - 1), true, dm_b, dm_i, dm_j);
            }
            const i64 jc = band_center(ci, aqp, atp, step);
            const i64 col = (i64)cj - (jc - cur_band);
            if (col < 0 || col >= BW) break;
            const u8 code = tr[(size_t)(ci - tile_lo) * (size_t)BW + (size_t)col];
            if (mode == 0) {
                const u8 hc = code & 7u;
                if (hc == 0) break;
                if (hc <= 3) {
                    q_start = ci; t_start = cj; alen++;
                    const u8 qa_c = q[ci], ta_c = t[cj];
                    if (want_str) {
                        out_q_rev->push_back(AA_LUT[qa_c < 22 ? qa_c : 21]);
                        out_t_rev->push_back(AA_LUT[ta_c < 22 ? ta_c : 21]);
                        if (out_ops_rev) out_ops_rev->push_back(hc);
                    }
                    if (matched) matched->push_back({ci, ta_c, (float)v_cur});
                    const int sub_c = (qa_c < 20 && ta_c < 20) ? (int)B62_I8[qa_c][ta_c] : ((qa_c == 20 || ta_c == 20) ? stop_pen : -1);
                    v_cur -= sub_c - ((hc >= 2) ? fs : 0);
                    if (qa_c < 20 && ta_c < 20 && qa_c == ta_c) n_id++;
                    else n_mis++;
                    if (hc == 2) { n_fs++; ci -= 2; }
                    else if (hc == 3) { n_fs++; ci -= 4; }
                    else { ci -= step; }
                    cj -= 1;
                } else if (hc == 4) { n_go++; mode = 1; }
                else { n_go++; mode = 2; }
            } else if (mode == 1) {
                q_start = ci; t_start = cj; alen++;
                if (want_str) {
                    const u8 ta_c = t[cj];
                    out_q_rev->push_back('-');
                    out_t_rev->push_back(AA_LUT[ta_c < 22 ? ta_c : 21]);
                    if (out_ops_rev) out_ops_rev->push_back(4u);
                }
                const bool ext = ((code >> 3) & 1u) != 0;
                v_cur += ext ? ge : go;
                cj -= 1;
                if (!ext) mode = 0;
            } else {
                q_start = ci; t_start = cj; alen++;
                if (want_str) {
                    const u8 qa_c = q[ci];
                    out_q_rev->push_back(AA_LUT[qa_c < 22 ? qa_c : 21]);
                    out_t_rev->push_back('-');
                    if (out_ops_rev) out_ops_rev->push_back(5u);
                }
                const bool ext = ((code >> 4) & 1u) != 0;
                v_cur += ext ? ge : go;
                ci -= step;
                if (!ext) mode = 0;
            }
        }
        dst[0] = q_start; dst[1] = bi;
        dst[2] = t_start; dst[3] = bj;
        dst[4] = alen;    dst[5] = n_id;
        dst[6] = n_mis;   dst[7] = n_go;
        dst[8] = n_fs;    dst[9] = best;
    }
};

extern "C" void fast_cpu_sw_b62_banded_traceback(
    i64 P, const i32* pair_q, const i32* pair_t, const i32* pair_qpos, const i32* pair_tpos,
    const i64* q_offsets, const u8* q_aa_flat, int q_stride,
    const i64* t_offsets, const u8* t_aa_flat,
    int half_band, int go, int ge, int fs, int stop_pen, i32* out_tb
) {
    if (P <= 0) return;
    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    {
        TraceOne trace{q_offsets, q_aa_flat, t_offsets, t_aa_flat, q_stride, half_band, go, ge, fs, stop_pen};
        #ifdef _OPENMP
        #pragma omp for schedule(dynamic, 16)
        #endif
        for (i64 k = 0; k < P; ++k) {
            trace(pair_q[k], pair_t[k], pair_qpos[k], pair_tpos[k], out_tb + k * 10);
        }
    }
}

// =============================================================================
// 4. Full Unbanded Gotoh Frameshift SW with Runtime CPUID AVX2 Dispatch!
//    - Portable scalar int32 on non-AVX2 / ARM64 / Apple Silicon
//    - Farrar 16-wide Striped AVX2 (__attribute__((target("avx2")))) when CPUID confirms AVX2
// =============================================================================
static inline i32 sw_b62_scalar_one(
    const u8* q, int Lq, int q_stride, const u8* t, int Lt, bool rev_t,
    int go, int ge, int fs, int stop_pen, int stop_score = 0
) {
    if (Lq <= 0 || Lt <= 0) return 0;
    const int NEG = -1000000;
    const int step = q_stride;
    std::vector<i32> H_ring((size_t)5 * (size_t)Lt, 0);
    std::vector<i32> F_ring((size_t)5 * (size_t)Lt, NEG);
    i32 best = 0;
    for (int i = 0; i < Lq; ++i) {
        u8 qa = q[i];
        const int8_t* brow = (qa < 20) ? B62_I8[qa] : nullptr;
        const bool q_stop = (qa == 20);
        i32* Hc = H_ring.data() + (size_t)(i % 5) * (size_t)Lt;
        i32* Fc = F_ring.data() + (size_t)(i % 5) * (size_t)Lt;
        const i32* Hm_step = (i >= step) ? (H_ring.data() + (size_t)((i - step) % 5) * (size_t)Lt) : nullptr;
        const i32* Fm_step = (i >= step) ? (F_ring.data() + (size_t)((i - step) % 5) * (size_t)Lt) : nullptr;
        const i32* Hm2 = (step == 3 && i >= 2) ? (H_ring.data() + (size_t)((i - 2) % 5) * (size_t)Lt) : nullptr;
        const i32* Hm4 = (step == 3 && i >= 4) ? (H_ring.data() + (size_t)((i - 4) % 5) * (size_t)Lt) : nullptr;
        i32 E = NEG, prev_h_step = 0, prev_h2 = 0, prev_h4 = 0;
        for (int j = 0; j < Lt; ++j) {
            u8 ta = rev_t ? t[Lt - 1 - j] : t[j];
            int sub = (brow && ta < 20) ? (int)brow[ta] : ((q_stop || ta == 20) ? stop_pen : -1);
            i32 diag = prev_h_step + sub;
            if (Hm2) { i32 d2 = prev_h2 + sub - fs; if (d2 > diag) diag = d2; }
            if (Hm4) { i32 d4 = prev_h4 + sub - fs; if (d4 > diag) diag = d4; }
            i32 f_val = NEG;
            if (Hm_step) { i32 fo = Hm_step[j] - go, fe = Fm_step[j] - ge; f_val = (fo > fe) ? fo : fe; }
            Fc[j] = f_val;
            i32 h = diag;
            if (E > h) h = E;
            if (f_val > h) h = f_val;
            if (h < 0) h = 0;
            Hc[j] = h;
            if (h > best) {
                best = h;
                if (stop_score > 0 && best >= stop_score) return stop_score;
            }
            i32 eo = h - go, ee = E - ge;
            E = (eo > ee) ? eo : ee;
            prev_h_step = Hm_step ? Hm_step[j] : 0;
            prev_h2 = Hm2 ? Hm2[j] : 0;
            prev_h4 = Hm4 ? Hm4[j] : 0;
        }
    }
    return best;
}

#if defined(PARALLAX_X86_RUNTIME_AVX2)
__attribute__((target("avx2")))
static inline __m256i shift_left_1_epi16_avx2(__m256i x, i16 fill0) {
    __m256i lo_to_hi = _mm256_permute2x128_si256(x, x, 0x08);
    __m256i sh = _mm256_alignr_epi8(x, lo_to_hi, 14);
    return _mm256_insert_epi16(sh, fill0, 0);
}

__attribute__((target("avx2")))
static i32 sw_b62_striped_avx2_one(
    const u8* q, int Lq, int q_stride, const u8* t, int Lt, bool rev_t,
    int go, int ge, int fs, int stop_pen, int stop_score,
    std::vector<i16>& prof, std::vector<i16>& H_ring, std::vector<i16>& F_ring
) {
    if (Lq <= 0 || Lt <= 0) return 0;
    const int step = q_stride;
    const int segLen = (Lt + 15) >> 4;
    const int stride16 = segLen * 16;
    const i16 NEG16 = -20000;
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_neg  = _mm256_set1_epi16(NEG16);
    const __m256i v_go   = _mm256_set1_epi16((i16)go);
    const __m256i v_ge   = _mm256_set1_epi16((i16)ge);
    const __m256i v_fs   = _mm256_set1_epi16((i16)fs);

    // Plain std::vector<i16> with unaligned loadu/storeu: 100% immune to pre-C++17 aligned-new limits (e.g. macOS x86_64 <10.13)!
    size_t need_p = (size_t)22 * (size_t)stride16;
    if (prof.size() < need_p) prof.resize(need_p);
    for (int qa = 0; qa < 22; ++qa) {
        const int8_t* brow = (qa < 20) ? B62_I8[qa] : nullptr;
        const bool q_stop = (qa == 20);
        i16* dst = prof.data() + (size_t)qa * (size_t)stride16;
        for (int s = 0; s < segLen; ++s) {
            i16* vptr = dst + (size_t)s * 16;
            for (int l = 0; l < 16; ++l) {
                int j = l * segLen + s;
                if (j < Lt) {
                    u8 ta = rev_t ? t[Lt - 1 - j] : t[j];
                    vptr[l] = (brow && ta < 20) ? (i16)brow[ta] : ((q_stop || ta == 20) ? (i16)stop_pen : (i16)-1);
                } else vptr[l] = NEG16;
            }
        }
    }

    size_t need_r = (size_t)5 * (size_t)stride16;
    if (H_ring.size() < need_r) H_ring.resize(need_r);
    if (F_ring.size() < need_r) F_ring.resize(need_r);
    std::memset(H_ring.data(), 0, need_r * sizeof(i16));
    std::fill_n(F_ring.data(), need_r, NEG16);
    __m256i v_best = v_zero;
    const bool has_stop = (stop_score > 0 && stop_score < 28000);
    const __m256i v_stop_m1 = has_stop ? _mm256_set1_epi16((i16)(stop_score - 1)) : v_zero;

    for (int i = 0; i < Lq; ++i) {
        u8 qa = q[i];
        int p_idx = (qa < 20) ? (int)qa : ((qa == 20) ? 20 : 21);
        const i16* prow = prof.data() + (size_t)p_idx * (size_t)stride16;
        i16* Hc = H_ring.data() + (size_t)(i % 5) * (size_t)stride16;
        i16* Fc = F_ring.data() + (size_t)(i % 5) * (size_t)stride16;
        const i16* Hm_step = (i >= step) ? (H_ring.data() + (size_t)((i - step) % 5) * (size_t)stride16) : nullptr;
        const i16* Fm_step = (i >= step) ? (F_ring.data() + (size_t)((i - step) % 5) * (size_t)stride16) : nullptr;
        const i16* Hm2 = (step == 3 && i >= 2) ? (H_ring.data() + (size_t)((i - 2) % 5) * (size_t)stride16) : nullptr;
        const i16* Hm4 = (step == 3 && i >= 4) ? (H_ring.data() + (size_t)((i - 4) % 5) * (size_t)stride16) : nullptr;

        __m256i v_ph_step = Hm_step ? shift_left_1_epi16_avx2(_mm256_loadu_si256((const __m256i*)(Hm_step + (size_t)(segLen - 1) * 16)), 0) : v_zero;
        __m256i v_ph2     = Hm2     ? shift_left_1_epi16_avx2(_mm256_loadu_si256((const __m256i*)(Hm2     + (size_t)(segLen - 1) * 16)), 0) : v_zero;
        __m256i v_ph4     = Hm4     ? shift_left_1_epi16_avx2(_mm256_loadu_si256((const __m256i*)(Hm4     + (size_t)(segLen - 1) * 16)), 0) : v_zero;
        __m256i v_E       = v_neg;

        for (int s = 0; s < segLen; ++s) {
            const size_t off = (size_t)s * 16;
            __m256i v_sub  = _mm256_loadu_si256((const __m256i*)(prow + off));
            __m256i v_diag = _mm256_adds_epi16(v_ph_step, v_sub);
            if (Hm2) v_diag = _mm256_max_epi16(v_diag, _mm256_subs_epi16(_mm256_adds_epi16(v_ph2, v_sub), v_fs));
            if (Hm4) v_diag = _mm256_max_epi16(v_diag, _mm256_subs_epi16(_mm256_adds_epi16(v_ph4, v_sub), v_fs));
            __m256i v_hm_s = Hm_step ? _mm256_loadu_si256((const __m256i*)(Hm_step + off)) : v_zero;
            __m256i v_F = Hm_step
                ? _mm256_max_epi16(_mm256_subs_epi16(v_hm_s, v_go), _mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(Fm_step + off)), v_ge))
                : v_neg;
            _mm256_storeu_si256((__m256i*)(Fc + off), v_F);
            __m256i v_h = _mm256_max_epi16(v_zero, _mm256_max_epi16(v_diag, _mm256_max_epi16(v_E, v_F)));
            _mm256_storeu_si256((__m256i*)(Hc + off), v_h);
            v_best = _mm256_max_epi16(v_best, v_h);
            v_E = _mm256_max_epi16(_mm256_subs_epi16(v_h, v_go), _mm256_subs_epi16(v_E, v_ge));
            v_ph_step = v_hm_s;
            v_ph2     = Hm2 ? _mm256_loadu_si256((const __m256i*)(Hm2 + off)) : v_zero;
            v_ph4     = Hm4 ? _mm256_loadu_si256((const __m256i*)(Hm4 + off)) : v_zero;
        }

        // Exact Farrar (2007) lazy-E loop: keep propagating across stripe wraps while ANY lane has v_E > v_h - v_go!
        v_E = shift_left_1_epi16_avx2(v_E, NEG16);
        int iter = 0;
        while (iter++ < 16) {
            bool carry = true;
            for (int s = 0; s < segLen; ++s) {
                const size_t off = (size_t)s * 16;
                __m256i v_h = _mm256_loadu_si256((const __m256i*)(Hc + off));
                __m256i v_h_minus_go = _mm256_subs_epi16(v_h, v_go);
                if (_mm256_movemask_epi8(_mm256_cmpgt_epi16(v_E, v_h_minus_go)) == 0) {
                    carry = false;
                    break;
                }
                v_h = _mm256_max_epi16(v_h, v_E);
                _mm256_storeu_si256((__m256i*)(Hc + off), v_h);
                v_best = _mm256_max_epi16(v_best, v_h);
                v_E = _mm256_subs_epi16(v_E, v_ge);
            }
            if (!carry) break;
            v_E = shift_left_1_epi16_avx2(v_E, NEG16);
        }
        if (has_stop && _mm256_movemask_epi8(_mm256_cmpgt_epi16(v_best, v_stop_m1)) != 0) {
            return stop_score;
        }
    }

    i16 b16[16];
    _mm256_storeu_si256((__m256i*)b16, v_best);
    i32 best = 0;
    for (int l = 0; l < 16; ++l) if (b16[l] > best) best = b16[l];
    return (best >= 28000) ? sw_b62_scalar_one(q, Lq, q_stride, t, Lt, rev_t, go, ge, fs, stop_pen, stop_score) : best;
}
#endif

static void sw_b62_batch_impl(
    i64 P, const i32* pair_q, const i32* pair_t,
    const i32* pair_q_off, const i32* pair_q_len,
    const i64* q_offsets, const u8* q_aa_flat, int q_stride,
    const i64* t_offsets, const u8* t_aa_flat, int rev_t,
    int go, int ge, int fs, int stop_pen, int force_scalar,
    const i32* stop_scores, float* out_nats
) {
    if (P <= 0) return;
    constexpr float HALFBIT_TO_NAT = 0.34657359027997264f;
    const bool use_avx2 = (force_scalar == 0) && cpu_supports_avx2_runtime();
    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    {
#if defined(PARALLAX_X86_RUNTIME_AVX2)
        std::vector<i16> prof, H_ring, F_ring;
#endif
        #ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
        #endif
        for (i64 k = 0; k < P; ++k) {
            i32 qi = pair_q[k], ti = pair_t[k];
            const u8* q = q_aa_flat + q_offsets[qi] + pair_q_off[k];
            int Lq = (int)pair_q_len[k];
            const u8* t = t_aa_flat + t_offsets[ti];
            int Lt = (int)(t_offsets[ti + 1] - t_offsets[ti]);
            const int stop_sc = stop_scores ? (int)stop_scores[k] : 0;
            i32 sc = 0;
#if defined(PARALLAX_X86_RUNTIME_AVX2)
            if (use_avx2) sc = sw_b62_striped_avx2_one(q, Lq, q_stride, t, Lt, rev_t != 0, go, ge, fs, stop_pen, stop_sc, prof, H_ring, F_ring);
            else          sc = sw_b62_scalar_one(q, Lq, q_stride, t, Lt, rev_t != 0, go, ge, fs, stop_pen, stop_sc);
#else
            (void)use_avx2;
            sc = sw_b62_scalar_one(q, Lq, q_stride, t, Lt, rev_t != 0, go, ge, fs, stop_pen, stop_sc);
#endif
            out_nats[k] = (float)sc * HALFBIT_TO_NAT;
        }
    }
}

extern "C" void fast_cpu_sw_b62_batch(
    i64 P, const i32* pair_q, const i32* pair_t,
    const i32* pair_q_off, const i32* pair_q_len,
    const i64* q_offsets, const u8* q_aa_flat, int q_stride,
    const i64* t_offsets, const u8* t_aa_flat, int rev_t,
    int go, int ge, int fs, int stop_pen, int force_scalar,
    float* out_nats
) {
    sw_b62_batch_impl(
        P, pair_q, pair_t, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, q_stride, t_offsets, t_aa_flat, rev_t,
        go, ge, fs, stop_pen, force_scalar, nullptr, out_nats
    );
}

extern "C" void fast_cpu_sw_b62_batch_stop(
    i64 P, const i32* pair_q, const i32* pair_t,
    const i32* pair_q_off, const i32* pair_q_len,
    const i64* q_offsets, const u8* q_aa_flat, int q_stride,
    const i64* t_offsets, const u8* t_aa_flat, int rev_t,
    int go, int ge, int fs, int stop_pen, int force_scalar,
    const i32* stop_scores, float* out_nats
) {
    sw_b62_batch_impl(
        P, pair_q, pair_t, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, q_stride, t_offsets, t_aa_flat, rev_t,
        go, ge, fs, stop_pen, force_scalar, stop_scores, out_nats
    );
}


// =============================================================================
// 5. Exact 20-AA Pure-BLOSUM62 Two-Sided MGF Solver (FP64, ~44x less RAM than 3D E_T!)
//    M_{Q,T}(lam) = pi_Q^T * exp(lam * B62) * pi_T
//    - Target side stores ONLY pi_T[UT][20] (160 B/target vs 7,040 B/target!).
//    - Query side batches E_Q[B][G][20] in blocks of <= 2,048 unique queries (<= 14 MB!).
//    - Strictly convex MGF with M(0)=1 -> check g=0 then 6-step binary search for exact first g with M(g) > 1.0,
//      followed by exact quadratic log-MGF root matching host_arrays.cpp::evo_mgf_two_sided_cpp!
// =============================================================================
static inline double quad_log_mgf_root_fast(
    double x0, double y0, double x1, double y1, double x2, double y2
) {
    double lin = x0 + (-y0 / std::max(1e-15, y1 - y0)) * (x1 - x0);
    double d01 = x0 - x1, d02 = x0 - x2, d12 = x1 - x2;
    if (std::fabs(d01) < 1e-12 || std::fabs(d02) < 1e-12 || std::fabs(d12) < 1e-12) return lin;
    double c0 = y0 / (d01 * d02);
    double c1 = y1 / ((-d01) * d12);
    double c2 = y2 / ((-d02) * (-d12));
    double A = c0 + c1 + c2;
    double B = -(c0 * (x1 + x2) + c1 * (x0 + x2) + c2 * (x0 + x1));
    double C = c0 * x1 * x2 + c1 * x0 * x2 + c2 * x0 * x1;
    if (std::fabs(A) < 1e-12) return lin;
    double disc = B * B - 4.0 * A * C;
    if (disc < 0.0) return lin;
    double sd = std::sqrt(disc);
    double r1 = (-B + sd) / (2.0 * A);
    double r2 = (-B - sd) / (2.0 * A);
    double lo = std::min(x0, x1), hi = std::max(x0, x1);
    bool ok1 = (r1 >= lo - 1e-9 && r1 <= hi + 1e-9);
    bool ok2 = (r2 >= lo - 1e-9 && r2 <= hi + 1e-9);
    if (ok1 && ok2) return (std::fabs(r1 - lin) <= std::fabs(r2 - lin)) ? r1 : r2;
    if (ok1) return r1;
    if (ok2) return r2;
    return lin;
}

extern "C" void fast_cpu_b62_mgf_two_sided(
    i64 P, i64 UQ, i64 UT, int G,
    const i64* pair_q_inv, const i64* pair_t_inv,
    const i32* uq_idx, const i32* uq_off, const i32* uq_len,
    const i64* q_offsets, const u8* q_aa_flat,
    const i64* uniq_t, const i64* t_offsets, const u8* t_aa_flat,
    const double* b62, const double* aa_bg,
    const double* lam_grid, double lam_ref, double lam0, int is_protein,
    float* out
) {
    if (P <= 0 || G <= 0) return;

    // Constant exp(lam_g * B62[b, a]) table: G * 20 * 20 * 8 B (~140 KB, 100% L2-resident!)
    std::vector<double> Eb((size_t)G * 20 * 20, 0.0);
    for (int g = 0; g < G; ++g) {
        const double lg = lam_grid[g];
        for (int b = 0; b < 20; ++b) {
            for (int a = 0; a < 20; ++a) {
                double v = lg * b62[b * 20 + a];
                if (v > 25.0) v = 25.0;
                Eb[((size_t)g * 20 + b) * 20 + a] = std::exp(v);
            }
        }
    }

    // Step 1: Compact target AA frequency vectors PI_T[UT][20] (160 B/target — 44x smaller than 3D E_T!)
    std::vector<double> PI_T((size_t)UT * 20, 0.0);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (i64 u = 0; u < UT; ++u) {
        const i64 ti = uniq_t[u];
        const i64 ts = t_offsets[ti], te = t_offsets[ti + 1];
        double cnt[20] = {};
        double n_v = 0.0;
        for (i64 j = ts; j < te; ++j) {
            const int ta = t_aa_flat[j];
            if (ta < 20) { cnt[ta] += 1.0; n_v += 1.0; }
        }
        double* dst = PI_T.data() + (size_t)u * 20;
        if (n_v <= 0.0) {
            for (int b = 0; b < 20; ++b) dst[b] = aa_bg[b];
        } else {
            const double st = std::sqrt(std::max(1.0, n_v));
            const double bt = st / (n_v + st);
            const double inv_n = (1.0 - bt) / n_v;
            for (int b = 0; b < 20; ++b) dst[b] = inv_n * cnt[b] + bt * aa_bg[b];
        }
    }

    // Step 2: Compact query AA frequency vectors PI_Q[UQ][20]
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
        const double sq = std::sqrt(std::max(1.0, l_eff_q));
        const double bq = sq / (l_eff_q + sq);
        const double ombq = 1.0 - bq;
        double* dst = PI_Q.data() + (size_t)uq * 20;
        for (int a = 0; a < 20; ++a) dst[a] = ombq * (q_cnt[a] / n_q) + bq * aa_bg[a];
        Q_OK[uq] = 1;
    }

    // Group pairs by uq chunk (at most 2,048 unique queries active at once -> E_Q <= 14 MB!)
    static constexpr i64 Q_BLK = 2048;
    const i64 n_qblks = (UQ + Q_BLK - 1) / Q_BLK;
    std::vector<i64> blk_cnt((size_t)n_qblks + 1, 0);
    for (i64 k = 0; k < P; ++k) blk_cnt[(size_t)(pair_q_inv[k] / Q_BLK) + 1]++;
    for (i64 b = 0; b < n_qblks; ++b) blk_cnt[(size_t)b + 1] += blk_cnt[(size_t)b];
    std::vector<i64> blk_cur = blk_cnt;
    std::vector<i64> pair_order((size_t)P);
    for (i64 k = 0; k < P; ++k) {
        i64 b = pair_q_inv[k] / Q_BLK;
        pair_order[(size_t)blk_cur[(size_t)b]++] = k;
    }

    std::vector<double> E_Q;
    for (i64 qb = 0; qb < n_qblks; ++qb) {
        const i64 p0 = blk_cnt[(size_t)qb], p1 = blk_cnt[(size_t)qb + 1];
        if (p0 >= p1) continue;
        const i64 q0 = qb * Q_BLK;
        const i64 q_cnt_b = std::min(Q_BLK, UQ - q0);
        E_Q.resize((size_t)q_cnt_b * (size_t)G * 20);

        // E_Q[local_uq, g, b] = sum_a PI_Q[uq, a] * Eb[g, b, a]
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (i64 luq = 0; luq < q_cnt_b; ++luq) {
            const i64 uq = q0 + luq;
            if (!Q_OK[(size_t)uq]) continue;
            const double* piq = PI_Q.data() + (size_t)uq * 20;
            double* dst_q = E_Q.data() + (size_t)luq * (size_t)G * 20;
            for (int g = 0; g < G; ++g) {
                const double* ebg = Eb.data() + (size_t)g * 400;
                double* acc = dst_q + (size_t)g * 20;
                for (int b = 0; b < 20; ++b) {
                    const double* row = ebg + (size_t)b * 20;
                    double s = 0.0;
                    for (int a = 0; a < 20; ++a) s += piq[a] * row[a];
                    acc[b] = s;
                }
            }
        }

        auto eval_m = [&](const double* eq_base, const double* pit, int g) -> double {
            const double* eqg = eq_base + (size_t)g * 20;
            double s = 0.0;
            for (int b = 0; b < 20; ++b) s += eqg[b] * pit[b];
            return s;
        };

        // Exact 6-step convex binary search for the unique crossing M(g) > 1.0!
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (i64 idx = p0; idx < p1; ++idx) {
            const i64 k = pair_order[(size_t)idx];
            const i64 uq = pair_q_inv[k];
            if (!Q_OK[(size_t)uq]) { out[k] = (float)lam0; continue; }
            const double* eq_base = E_Q.data() + (size_t)(uq - q0) * (size_t)G * 20;
            const double* pit = PI_T.data() + (size_t)pair_t_inv[k] * 20;

            double m0 = eval_m(eq_base, pit, 0);
            double lam_star = lam_grid[G - 1];
            if (m0 > 1.0) {
                lam_star = lam_grid[0] * 0.5;
            } else {
                // Binary search smallest g in [1..G-1] with M(g) > 1.0 (strictly convex MGF with M(0)=1, M(g0)<=1!)
                int lo = 1, hi = G;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (eval_m(eq_base, pit, mid) > 1.0) hi = mid;
                    else lo = mid + 1;
                }
                if (lo < G) {
                    int g = lo;
                    double prev_m = eval_m(eq_base, pit, g - 1);
                    double s = eval_m(eq_base, pit, g);
                    const double y0 = std::log(std::max(prev_m, 1e-15));
                    const double y1 = std::log(std::max(s, 1e-15));
                    if (g + 1 < G) {
                        double s2 = eval_m(eq_base, pit, g + 1);
                        lam_star = quad_log_mgf_root_fast(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g + 1], std::log(std::max(s2, 1e-15)));
                    } else if (g - 2 >= 0) {
                        double sm = eval_m(eq_base, pit, g - 2);
                        lam_star = quad_log_mgf_root_fast(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g - 2], std::log(std::max(sm, 1e-15)));
                    } else {
                        lam_star = lam_grid[g - 1] + (-y0 / std::max(1e-15, y1 - y0)) * (lam_grid[g] - lam_grid[g - 1]);
                    }
                }
            }
            out[k] = (float)(lam0 * std::min(1.0, std::max(0.05, lam_star / lam_ref)));
        }
    }
}

// Exact keys: one common base plus each cyclic line of the seven-point
// projective plane. Every pair of offsets in [1,7] occurs together once.
// The context extends from -4 to +11 inclusive. A nibble carries a reduced
// residue 0..10, or a side-specific sentinel (14 for query, 15 for target).
// Observe the unique shortest line directly. Query the remaining six
// lines using the inferred representative.
namespace projective {
constexpr u32 keys = 20 * 20 * 20 * 20;
constexpr int lines[][3] = {{1, 2, 4}, {1, 3, 7}, {1, 5, 6}, {2, 3, 5}, {2, 6, 7}, {3, 4, 6}, {4, 5, 7}};
static inline u64 mark_unknown(u64 x) { return x & (x << 1) & 0x8888888888888888ULL; }
static inline u64 mark_equal(u64 x) {
    constexpr u64 a = 0x7777777777777777ULL;
    return ~(((x & a) + a) | x | a);
}
// At most twelve marks: no carry to an adjacent nibble. This works on
// non-POPCNT CPUs without a helper call for every collision.
static inline int tally(u64 marks) { return int(((marks >> 3) * 0x1111111111111111ULL) >> 60); }
static inline u32 key4(const u8* p, int a, int b, int c) {
    const u32 x = p[0], y = p[a], z = p[b], w = p[c];
    if (std::max({x, y, z, w}) >= 20)
        return keys;
    return ((x * 20 + y) * 20 + z) * 20 + w;
}
static inline u64 ctx_roll(u64 x, const u8* p, i64 pos, int n, u8 pad) {
    const u8 aa = pos >= 0 && pos < n ? p[pos] : (u8)21;
    return (x >> 4) | ((u64)(aa < 20 ? AA_TO_R11_20[aa] : pad) << 60);
}
static inline u64 ctx_first(const u8* p, int n, u8 pad) {
    u64 x = 0;
    for (int i = -5; i < 11; ++i)
        x = ctx_roll(x, p, i, n, pad);
    return x;
}
#if defined(PARALLAX_X86_RUNTIME_AVX2)
// Nibble-local zero marks represent all twelve exact reduced-letter
// comparisons. Each mark contributes 8 to the horizontal byte sum.
__attribute__((target("avx2"))) static inline u32 extend_mask(__m256i target, __m256i omit, const u64* p) {
    const __m256i a = _mm256_set1_epi64x(0x7777777777777777ull);
    const __m256i b = _mm256_set1_epi64x(0x0808080808080808ull);
    const __m256i words = _mm256_loadu_si256((const __m256i*)p);
    const __m256i x = _mm256_or_si256(_mm256_xor_si256(words, target), omit);
    const __m256i neq = _mm256_or_si256(x, _mm256_add_epi64(_mm256_and_si256(x, a), a));
    const __m256i lo = _mm256_andnot_si256(neq,b);
    const __m256i hi = _mm256_andnot_si256(_mm256_srli_epi16(neq,4),b);
    const __m256i sum = _mm256_sad_epu8(_mm256_add_epi8(lo,hi),_mm256_setzero_si256());
    const __m256i need = _mm256_and_si256(_mm256_srli_epi64(words,13),_mm256_set1_epi64x(120));
    const __m256i fail = _mm256_cmpgt_epi64(need,sum);
    return 15u ^ _mm256_movemask_pd(_mm256_castsi256_pd(fail));
}

template <typename Row, typename Accept, typename Other>
__attribute__((target("avx2"))) static void extend_rows(const Row* rows, size_t n,
        const std::vector<u64>* contexts, const u64* omit, Accept accept, Other other) {
    for (size_t v = 0; v < n; ++v) {
        const auto& row = rows[v];
        if (mark_unknown(row.ctx)) { other(row); continue; }
        const __m256i target = _mm256_set1_epi64x(row.ctx), mask = _mm256_set1_epi64x(omit[row.line]);
        const auto* words = contexts[row.line].data();
        for (size_t i=row.lo; i<row.hi; i+=4) {
            u32 hits=extend_mask(target,mask,words+i);
            while(hits) {
                const size_t p=i+__builtin_ctz(hits);
                if(p>=row.hi) break;
                accept(row,p);
                hits &= hits-1;
            }
        }
    }
}
#endif

#if defined(PARALLAX_X86_RUNTIME_AVX512)
// The MSB of a nibble is set exactly when XOR has four zero bits:
// neither the MSB itself nor the carry from adding seven is set.
// Count only the twelve unprojected letters. Popcount is per 64-bit
// context, so no lane can borrow evidence from another seed.
__attribute__((target("avx512f,avx512vpopcntdq"))) static inline u32 context_mask(__m512i target, __m512i keep,
                                                                                  const u64* p) {
    const __m512i low = _mm512_set1_epi64(0x7777777777777777ULL);
    const __m512i words = _mm512_loadu_si512(p);
    const __m512i x = _mm512_xor_si512(words, target);
    const __m512i sum = _mm512_add_epi64(_mm512_and_si512(x, low), low);
    const __m512i eq = _mm512_ternarylogic_epi64(x, sum, keep, 0x02);
    const __m512i need = _mm512_and_si512(_mm512_maskz_srli_epi64(0xff, words, 16), _mm512_set1_epi64(15));
    return _mm512_cmpge_epi64_mask(_mm512_popcnt_epi64(eq), need);
}

template <typename Row, typename Accept, typename Other>
__attribute__((target("avx512f,avx512vpopcntdq"))) static void
context_rows(const Row* rows, size_t n, const std::vector<u64>* contexts, const u64* omit, Accept accept,
             Other other) {
    for (size_t v = 0; v < n; ++v) {
        const auto& row = rows[v];
        if (mark_unknown(row.ctx)) {
            other(row);
            continue;
        }
        const __m512i target = _mm512_set1_epi64(row.ctx);
        const __m512i keep = _mm512_set1_epi64(0x8888888888888888ULL & ~omit[row.line]);
        const auto* words = contexts[row.line].data();
        for (size_t i = row.lo; i < row.hi; i += 8) {
            u32 hits = context_mask(target, keep, words + i);
            while (hits) {
                const size_t p = i + __builtin_ctz(hits);
                if (p >= row.hi) break;
                accept(row, p);
                hits &= hits - 1;
            }
        }
    }
}

struct WindowScores {
    CompactScores compact;
    alignas(64) u8 distance[64]{};
    explicit WindowScores(const int8_t b62[1024]) {
        compact.pack([&](int i, int j) { return b62[32 * i + j]; });
        for (int i = 0; i < 32; ++i) {
            distance[i] = 32 + i;
            distance[32 + i] = 31 - i;
        }
    }
};

// A segment of sixteen signed substitutions has all prefixes in
// [-64,176]. Adding 64 encodes every one exactly as an unsigned byte.
// Each half performs two parallel scans; the endpoint drawdown of the
// first raises the floor in the second. A masked suffix contributes
// zeros, not new matches. The scalar recurrence takes over if needed.
__attribute__((target("avx512f,avx512bw,avx512vbmi"))) static int
walk_window(const u8* q, i64 fq, const u8* t, i64 ft, int forward, int backward, int drop, const int8_t* table,
            const WindowScores& ws, int& through) {
    const __m512i x = _mm512_loadu_si512(q + fq - 32);
    const __m512i y = _mm512_min_epu8(_mm512_loadu_si512(t + ft - 32), _mm512_set1_epi8(21));
    const __m512i z = ws.compact.lookup(x, y);
    const u64 live = ((1ULL << std::min(32, forward)) - 1) | (((1ULL << std::min(32, backward)) - 1) << 32);
    __m512i s = _mm512_maskz_permutexvar_epi8(live, _mm512_load_si512(ws.distance), z);
    s = _mm512_add_epi8(s, _mm512_bslli_epi128(s, 1));
    s = _mm512_add_epi8(s, _mm512_bslli_epi128(s, 2));
    s = _mm512_add_epi8(s, _mm512_bslli_epi128(s, 4));
    s = _mm512_add_epi8(s, _mm512_bslli_epi128(s, 8));
    const __m512i bias = _mm512_set1_epi8(64);
    s = _mm512_add_epi8(s, bias);
    __m512i m = _mm512_max_epu8(s, bias);
    m = _mm512_max_epu8(m, _mm512_bslli_epi128(m, 1));
    m = _mm512_max_epu8(m, _mm512_bslli_epi128(m, 2));
    m = _mm512_max_epu8(m, _mm512_bslli_epi128(m, 4));
    m = _mm512_max_epu8(m, _mm512_bslli_epi128(m, 8));
    const __m512i link = _mm512_set_epi32(0x2f2f2f2f, 0x2f2f2f2f, 0x2f2f2f2f, 0x2f2f2f2f, 0, 0, 0, 0, 0x0f0f0f0f,
                                          0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0, 0, 0, 0);
    const __m512i carry =
        _mm512_add_epi8(bias, _mm512_maskz_permutexvar_epi8(0xffff0000ffff0000ULL, link, _mm512_sub_epi8(m, s)));
    m = _mm512_max_epu8(m, carry);
    const u64 fail = _mm512_cmpgt_epu8_mask(_mm512_sub_epi8(m, s), _mm512_set1_epi8((char)drop));
    const u32 f = (u32)fail, b = (u32)(fail >> 32);
    const int fi = __builtin_ctz(f | (1u << 31));
    const int bi = __builtin_ctz(b | (1u << 31));
    alignas(64) u8 sums[64], highs[64];
    _mm512_store_si512(sums, s);
    _mm512_store_si512(highs, m);
    int best_f = highs[fi] - 64 + (fi >= 16 ? sums[15] - 64 : 0);
    int best_b = highs[32 + bi] - 64 + (bi >= 16 ? sums[47] - 64 : 0);
    const __m512i prev = _mm512_mask_mov_epi8(_mm512_bslli_epi128(m, 1), 0x10001, carry);
    const u32 improved = (u32)_mm512_cmpgt_epu8_mask(m, prev);
    const u32 before = (f & (0u - f)) - 1;
    int peak = (improved & before) ? 32 - __builtin_clz(improved & before) : 0;
    const __m512i start = _mm512_mask_permutexvar_epi8(bias, 0xffff0000, link, s);
    const __m512i threshold = _mm512_subs_epu8(_mm512_set1_epi8((char)128), start);
    const u32 negative = (u32)_mm512_cmplt_epu8_mask(s, threshold);
    int stop = negative ? __builtin_ctz(negative) : forward;
    if (!f && forward > 32) {
        int value = sums[15] + sums[31] - 128;
        for (int i = 32; i < forward; ++i) {
            value += table[32 * q[fq + i] + t[ft + i]];
            if (value > best_f) {
                best_f = value;
                peak = i + 1;
            } else if (best_f - value > drop) break;
            if (value < 0) stop = std::min(stop, i);
        }
    }
    if (!b && backward > 32) {
        int value = sums[47] + sums[63] - 128;
        for (int i = 33; i <= backward; ++i) {
            value += table[32 * q[fq - i] + t[ft - i]];
            if (value > best_b) best_b = value;
            else if (best_b - value > drop) break;
        }
    }
    through = std::min(peak, stop);
    return best_f + best_b;
}
// One necessary condition per key. Use each nibble as a set of four
// residue classes and OR the sets over all postings. Colliding classes
// can only add matches. Missing target residues supply all four bits:
// an observed success contributes at least as much as missing evidence.
// Hence the union count cannot be below the smallest required number of
// successes if ANY posting passes. Never admit from this screen: gather
// the original full contexts for every survivor and check them exactly.
struct SparseProbe {
    std::vector<u64> screen;
    alignas(64) u8 key_index[64], reduce[64], pair_index[64], successor[64];
    template <class Range> void build(const Range* ranges, const std::vector<u64>& contexts) {
        screen.resize(keys);
        for (u32 k = 0; k < keys; ++k) {
            const auto v = ranges[k];
            u64 need = 15, patterns = 0;
            for (u32 i = v.first; i < v.second; ++i) {
                const u64 w = contexts[i];
                need = std::min<u64>(need, w >> 16 & 15);
                for (int b = 0; b < 64; b += 4) patterns |= 1ull << (b + ((w >> b) & 3));
            }
            screen[k] = (patterns & ~(15ull << 16)) | (need << 16);
        }
        for (int i = 0; i < 64; ++i) {
            const int col = i % 4;
            // First projected tuple: p[0], p[1], p[2], p[4]. Four
            // preceding letters belong to the full 16-letter context.
            key_index[i] = 4 + i / 4 + (col == 0 ? 0 : lines[0][col - 1]);
            successor[i] = (u8)(i + 1);
            reduce[i] = (u8)(i < 20 ? AA_TO_R11_20[i] : 15);
            pair_index[i] = (u8)((i / 8) + 2 * (i % 8));
        }
    }
    template <int tile, class Range, class Probe>
    __attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vpopcntdq"))) size_t
    probe(const u8* t, int n, int base, int last, const Range* ranges, u64 omit, Probe* out) const {
        const int len = last - base;
        u8 padded[tile + 32];
        const int left = std::min(4, base);
        const int right = (int)std::min<i64>(n - base, len + 11);
        std::fill_n(padded, 4 - left, 21);
        std::memcpy(padded + 4 - left, t + base - left, right + left);
        std::fill(padded + 4 + right, padded + tile + 32, 21);
        const __m512i indices = _mm512_load_si512(key_index);
        const __m512i reduced = _mm512_load_si512(reduce);
        const __m512i pairs = _mm512_load_si512(pair_index);
        const __m512i step = _mm512_set1_epi8(8);
        const __m512i keep = _mm512_set1_epi64(~omit);
        const __m512i hot = _mm512_set1_epi32(0x08040201);
        const __m512i zero = _mm512_setzero_si512();
        size_t tail = 0;
        for (int d = 0; d < len; d += 16) {
            const __m512i aa =
                _mm512_min_epu8(_mm512_maskz_loadu_epi8(UINT32_MAX, padded + d), _mm512_set1_epi8(21));
            const __m512i parts = _mm512_permutexvar_epi8(indices, _mm512_min_epu8(aa, _mm512_set1_epi8(19)));
            // Multiply-add adjacent letters as base-20 digits, then join
            // the pairs as base-400 digits to form 16 independent indices.
            const __m512i two = _mm512_maddubs_epi16(parts, _mm512_set1_epi16((1 << 8) + 20));
            const __m512i k = _mm512_madd_epi16(two, _mm512_set1_epi32((1 << 16) + 20 * 20));
            const __m512i r = _mm512_permutexvar_epi8(aa, reduced);
            const __m512i next = _mm512_load_si512(successor);
            const __m512i h =
                _mm512_mask_mov_epi8(_mm512_permutexvar_epi8(r, hot),
                                     _mm512_cmpeq_epi8_mask(r, _mm512_set1_epi8(15)), _mm512_set1_epi8(15));
            const __m512i both = _mm512_or_si512(h, _mm512_slli_epi16(_mm512_permutexvar_epi8(next, h), 4));
            const __m512i ctx[2] = {_mm512_permutexvar_epi8(pairs, both),
                                    _mm512_permutexvar_epi8(_mm512_add_epi8(pairs, step), both)};
            const __m256i key[2] = {_mm512_maskz_extracti64x4_epi64(15, k, 0),
                                    _mm512_maskz_extracti64x4_epi64(15, k, 1)};
            alignas(64) u64 words[16];
            alignas(64) u32 ids[16];
            u32 match = 0;
            for (int half = 0; half < 2; ++half) {
                const __m512i q = _mm512_mask_i32gather_epi64(zero, 255, key[half], screen.data(), 8);
                const __m512i eq = _mm512_ternarylogic_epi64(ctx[half], q, keep, 0x80);
                const __m512i need = _mm512_and_si512(_mm512_maskz_srli_epi64(255, q, 16), _mm512_set1_epi64(15));
                match |= u32(_mm512_cmpge_epi64_mask(_mm512_popcnt_epi64(eq), need)) << (8 * half);
            }
            if (!match) continue;
            const __m512i exact = _mm512_or_si512(r, _mm512_slli_epi16(_mm512_permutexvar_epi8(next, r), 4));
            _mm512_store_si512(words, _mm512_permutexvar_epi8(pairs, exact));
            _mm512_store_si512(words + 8, _mm512_permutexvar_epi8(_mm512_add_epi8(pairs, step), exact));
            _mm512_store_si512(ids, k);
            while (match) {
                const int i = __builtin_ctz(match);
                if (i >= len - d) break;
                match &= match - 1;
                const u64 ctxword = words[i];
                if (mark_unknown(ctxword) & omit) continue;
                const auto range = ranges[ids[i]];
                if (range.first != range.second)
                    out[tail++] = {ctxword, (u32)(base + d + i), 0, range.first, range.second};
            }
        }
        return tail;
    }
};
#endif
// The six non-leading projections are two families of shifted triples.
// A=(0,1,3): append j+7 or prepend j-2 or j-3.
// B=(0,4,5): append j+7 or prepend j-1 or j-2.
// Store all three 20-bit sets in one word, with a zero sentinel bit for
// unknowns in each set. A zero answer certifies that no key can occur.
struct TripleSets {
    static constexpr int radix=21, dim=radix*radix*radix;
    std::vector<u64> a,b;
    static inline int triple(u32 x,u32 y,u32 z) {return (x*radix+y)*radix+z;}
    void build(const std::vector<std::pair<u32,u32>>& runs) {
        a.assign(dim,0); b.assign(dim,0);
        for (u32 k=0;k<keys;++k) {
            u32 s0=k/8000, s1=k/400%20, s2=k/20%20, s3=k%20;
            const int head=triple(s0,s1,s2), tail=triple(s1,s2,s3);
            auto has=[&](int line) {auto r=runs[line*keys+k]; return r.first!=r.second;};
            if(has(0)) a[head]|=1ull<<s3;
            if(has(1)) b[tail]|=1ull<<(s0+radix);
            if(has(2)) a[tail]|=1ull<<(s0+radix);
            if(has(3)) b[tail]|=1ull<<(s0+2*radix);
            if(has(4)) a[tail]|=1ull<<(s0+2*radix);
            if(has(5)) b[head]|=1ull<<s3;
        }
    }
#if defined(PARALLAX_X86_RUNTIME_AVX512)
    struct Layout {
        alignas(64) u8 tri_a[64]{}, tri_b[64]{}, r11[64]{};
        Layout() {
            for (int i = 0; i < 64; ++i) {
                const int j = i / 4;
                tri_a[i] = j + (i % 4 == 0 ? 0 : i % 4 == 1 ? 1 : 3);
                tri_b[i] = j + (i % 4 == 0 ? 0 : i % 4 == 1 ? 4 : 5);
                r11[i] = (u8)(i < 20 ? AA_TO_R11_20[i] : 15);
            }
        }
    } layout;
    // A triple at k can start a tuple or finish one at k-1, k-2 or k-3.
    // Shift the resulting masks to their original anchors, then probe only
    // those positions. The three look-ahead rows cover tile boundaries.
    template <int tile, class Range, class Probe>
    __attribute__((target("avx512f,avx512bw,avx512vbmi"))) size_t probe_all(const u8* t, int n, int base, int last,
                                                                            const Range* range, Probe* out) const {
        constexpr int prefix = 4;
        const int len = last - base;
        u8 buf[tile + 64];
        u8* p = buf + prefix;
        const int back = std::min(base, prefix), ahead = std::min(len + 11, n - base);
        std::fill(buf, p - back, 20);
        std::memcpy(p - back, t + base - back, back + ahead);
        for (int k = -back; k < ahead; ++k) if (p[k] > 20) p[k] = 20;
        std::fill(p + ahead, buf + tile + 64, 20);
        const __m512i cols_a = _mm512_load_si512(layout.tri_a);
        const __m512i cols_b = _mm512_load_si512(layout.tri_b);
        const __m512i reduce = _mm512_load_si512(layout.r11);
        const __m512i zero = _mm512_setzero_si512();
        const __m512i one = _mm512_set1_epi64(1);
        const __m512i m1 = _mm512_set1_epi32(0x10100 + radix);
        const __m512i m2 = _mm512_set1_epi32(0x10000 + radix);
        const __m512i bound = _mm512_set1_epi8(20);
        size_t tail = 0;
        unsigned carry = 0;
        for (int d = 0; d < len + 3; d += 16) {
            const __m512i v = _mm512_min_epu8(_mm512_maskz_loadu_epi8(UINT32_MAX, p + d), bound);
            const __m512i u = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_permutexvar_epi8(cols_a, v), m1), m2);
            const __m512i w = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_permutexvar_epi8(cols_b, v), m1), m2);
            const __m256i uk[2] = {_mm512_maskz_extracti64x4_epi64(15, u, 0),
                                   _mm512_maskz_extracti64x4_epi64(15, u, 1)};
            const __m256i wk[2] = {_mm512_maskz_extracti64x4_epi64(15, w, 0),
                                   _mm512_maskz_extracti64x4_epi64(15, w, 1)};
            unsigned yes = carry;
            for (int part = 0; part < 2; ++part) {
                const __m512i va = _mm512_mask_i32gather_epi64(zero, 255, uk[part], a.data(), 8);
                const __m512i vb = _mm512_mask_i32gather_epi64(zero, 255, wk[part], b.data(), 8);
                const u8* anchor = p + d + part * 8;
                const __m512i m7 = _mm512_sllv_epi64(
                    one, _mm512_maskz_cvtepu8_epi64(255, _mm_loadl_epi64((const __m128i*)(anchor + 7))));
                const __m512i n1 = _mm512_sllv_epi64(
                    _mm512_set1_epi64(1ULL << radix),
                    _mm512_maskz_cvtepu8_epi64(255, _mm_loadl_epi64((const __m128i*)(anchor - 1))));
                const __m512i n2 = _mm512_sllv_epi64(
                    _mm512_set1_epi64(1ULL << radix),
                    _mm512_maskz_cvtepu8_epi64(255, _mm_loadl_epi64((const __m128i*)(anchor - 2))));
                const __m512i n3 = _mm512_sllv_epi64(
                    _mm512_set1_epi64(1ULL << (2 * radix)),
                    _mm512_maskz_cvtepu8_epi64(255, _mm_loadl_epi64((const __m128i*)(anchor - 3))));
                const u32 append = _mm512_test_epi64_mask(m7, _mm512_or_si512(va, vb));
                const u32 push1 = _mm512_test_epi64_mask(n1, vb);
                const u32 push2 =
                    _mm512_test_epi64_mask(n2, _mm512_or_si512(va, _mm512_maskz_srli_epi64(255, vb, radix)));
                const u32 push3 = _mm512_test_epi64_mask(n3, va);
                yes |= ((append << 3) | (push1 << 2) | (push2 << 1) | push3) << (8 * part);
            }
            if (!d) yes &= ~7u;
            carry = yes >> 16;
            yes &= 65535u;
            while (yes) {
                const int j = d + (int)__builtin_ctz(yes) - 3;
                if (j >= len) break;
                yes &= yes - 1;
                const u8* key = p + j;
                const __m512i x = _mm512_min_epu8(_mm512_maskz_loadu_epi8(65535, key - 4), bound);
                const __m512i symbols = _mm512_permutexvar_epi8(x, reduce);
                const __m128i low = _mm512_maskz_extracti32x4_epi32(15, symbols, 0);
                const __m128i pairs = _mm_maddubs_epi16(low, _mm_set1_epi16(0x1001));
                const u64 word = (u64)_mm_cvtsi128_si64(_mm_packus_epi16(pairs, pairs));
                for (int sh = 1; sh < 7; ++sh) {
                    const auto* l = lines[sh];
                    const u32 id = key4(key, l[0], l[1], l[2]);
                    if (id == keys) continue;
                    const auto v = range[(sh - 1) * keys + id];
                    out[tail] = {word, (u32)(j + base), u32(sh - 1), v.first, v.second};
                    tail += v.first != v.second;
                }
            }
        }
        return tail;
    }
#endif
    template<int tile> void probe(const u8* t, int left, int len, u8* flags) const {
        u8 p[tile+7];
        int size=std::min(left,len+7);
        for(int j=0;j<size;++j) p[j]=std::min<u8>(20,t[j]);
        for(int j=size;j<len+7;++j) p[j]=20;
        auto set_a=[&](int j) {return a[triple(p[j],p[j+1],p[j+3])];};
        auto set_b=[&](int j) {return b[triple(p[j],p[j+4],p[j+5])];};
        u64 a0=set_a(0),a1=set_a(1),a2=set_a(2),b0=set_b(0),b1=set_b(1);
        for(int j=0;j<len;++j) {
            u64 a3=set_a(j+3),b2=set_b(j+2);
            u64 append=(a0|b0)>>p[j+7];
            u64 prepend=(((a2|b1)>>radix)|((a3|b2)>>(2*radix)))>>p[j];
            flags[j]=(append|prepend)&1;
            a0=a1;a1=a2;a2=a3;b0=b1;b1=b2;
        }
    }
};
} // namespace projective

// First radix digit scatters (fingerprint, row) to contiguous memory;
// the remaining digits are comparison-sorted within independent buckets.
// Identical hashes use physical row order here. The caller compares actual
// sequence bytes and labels before assigning any tie rank or copy group.
extern "C" void fast_cpu_fingerprint_order(i64 n, const u64* codes, i64* order) {
    if (n <= 0) return;
    constexpr int radix = 256;
    struct Item {
        u64 key;
        i64 row;
    };
    std::vector<Item> items((size_t)n);
    int slices = 1;
#ifdef _OPENMP
    slices = omp_get_max_threads();
#endif
    std::vector<i64> count((size_t)slices * radix, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int k = 0; k < slices; ++k) {
        auto h = count.data() + k * radix;
        for (i64 i = n * k / slices; i < n * (k + 1) / slices; ++i) ++h[codes[i] >> 56];
    }
    i64 start[radix + 1]{};
    for (int b = 0; b < radix; ++b) {
        i64 pos = start[b];
        for (int k = 0; k < slices; ++k) {
            auto& x = count[k * radix + b];
            const i64 total = x;
            x = pos;
            pos += total;
        }
        start[b + 1] = pos;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int k = 0; k < slices; ++k) {
        auto h = count.data() + k * radix;
        for (i64 i = n * k / slices; i < n * (k + 1) / slices; ++i) items[h[codes[i] >> 56]++] = {codes[i], i};
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int b = 0; b < radix; ++b) {
        std::sort(items.begin() + start[b], items.begin() + start[b + 1],
                  [](Item x, Item y) { return x.key != y.key ? x.key < y.key : x.row < y.row; });
        for (i64 i = start[b]; i < start[b + 1]; ++i) order[i] = items[i].row;
    }
}

// Stable sequence fingerprints used only to order ties between equal
// ungapped scores. Equal fingerprints are disambiguated by the caller.
extern "C" void fast_cpu_tie_codes(i64 n, const i64* off, const u8* aa, u64* codes) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (i64 i = 0; i < n; ++i) {
        u64 s = 1;
        for (i64 j = off[i]; j < off[i + 1]; ++j)
            s = s * 257 + aa[j] + 1;
        codes[i] = s;
    }
}

extern "C" i64 fast_cpu_prefilter_evidence(i64 Nq, const i64* q_offsets, const u8* q_aa_flat, int q_stride,
                                            i64 Nt, const i64* t_offsets, const u8* t_aa_flat, int first_shape,
                                            int n_shapes, int min_ungap, int xdrop, int top_k, const u32* tie,
                                            const double* target_starts, const double* eligible,
                                            double ungapped_rate, const double* assoc, double survival,
                                            i32* out_t_idx, i16* out_scores, i32* out_qpos, i32* out_tpos,
                                            i32* out_counts, double penalty, const i32* floor, i64 capacity,
                                            i32* panel, const i32* previous,
                                            i32* out_dmin = nullptr, i32* out_dmax = nullptr) {
    using namespace projective;
    if (Nq <= 0 || Nt <= 0 || top_k <= 0) {
        if (out_counts && Nq > 0)
            std::fill_n(out_counts, Nq, 0);
        return 0;
    }
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif

    int8_t b62_32[1024];
    for (int a = 0; a < 32; ++a) {
        int aa = (a < 22) ? a : 21;
        for (int b = 0; b < 32; ++b) {
            int bb = (b < 22) ? b : 21;
            b62_32[(a << 5) | b] =
                (aa < 20 && bb < 20) ? B62_I8[aa][bb] : ((aa == 20 || bb == 20) ? (int8_t)-4 : (int8_t)-1);
        }
    }

    const int n_fr = (q_stride == 3) ? 3 : 1;
    const i64 Nf = Nq * n_fr;
    std::vector<i64> f_off((size_t)(Nf + 1), 0);
    int max_flen = 0;
    for (i64 qi = 0; qi < Nq; ++qi) {
        int qlen = (int)(q_offsets[qi + 1] - q_offsets[qi]);
        if (n_fr == 1) {
            f_off[(size_t)(qi + 1)] = f_off[(size_t)qi] + qlen;
            if (qlen > max_flen)
                max_flen = qlen;
        } else {
            for (int f = 0; f < 3; ++f) {
                int fl = (qlen > f) ? ((qlen - f + 2) / 3) : 0;
                f_off[(size_t)(qi * 3 + f + 1)] = f_off[(size_t)(qi * 3 + f)] + fl;
                if (fl > max_flen)
                    max_flen = fl;
            }
        }
    }
    const i64 tot_f_aa = f_off[(size_t)Nf];
    std::vector<u8> f_aa((size_t)tot_f_aa);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (i64 qi = 0; qi < Nq; ++qi) {
        const u8* qa = q_aa_flat + q_offsets[qi];
        int qlen = (int)(q_offsets[qi + 1] - q_offsets[qi]);
        if (n_fr == 1) {
            i64 d0 = f_off[(size_t)qi];
            for (int p = 0; p < qlen; ++p) {
                u8 a = qa[p];
                f_aa[(size_t)(d0 + p)] = (a < 22u) ? a : (u8)21u;
            }
        } else {
            for (int f = 0; f < 3; ++f) {
                i64 d0 = f_off[(size_t)(qi * 3 + f)];
                int fl = (int)(f_off[(size_t)(qi * 3 + f + 1)] - d0);
                for (int a = 0; a < fl; ++a) {
                    u8 c = qa[f + a * 3];
                    f_aa[(size_t)(d0 + a)] = (c < 22u) ? c : (u8)21u;
                }
            }
        }
    }

    struct Cand {
        i32 t_idx;
        i16 score;
        i32 q_pos;
        i32 t_pos;
        i32 d_min;
        i32 d_max;
    };
    auto cmp_cand = [tie](const Cand& a, const Cand& b) {
        if (a.score != b.score)
            return a.score > b.score;
        return tie[a.t_idx] < tie[b.t_idx];
    };
    std::vector<std::vector<Cand>> global_cands((size_t)Nq);
    for (i64 qi = 0; qi < Nq; ++qi)
        global_cands[(size_t)qi].reserve((size_t)std::min(top_k, 64));
    std::vector<i32> kth_thr((size_t)Nq, min_ungap);
    std::vector<u32> kth_tie(Nq, UINT32_MAX);
    std::vector<size_t> retained(Nq, 0);

    // A homolog emits residues conditional on their positions in the query.
    // The null permits the *same* composition but erases order: draw a source
    // position uniformly, then emit from the very same transition kernel.
    double trans[20][20], within[20]{};
    for (int i = 0; i < 20; ++i) {
        double norm = 0;
        for (int j = 0; j < 20; ++j) {
            trans[i][j] = AA_BG_20_F32[j] * std::exp(ungapped_rate * B62_I8[i][j]);
            norm += trans[i][j];
        }
        for (int j = 0; j < 20; ++j) {
            trans[i][j] /= norm;
            if (AA_TO_R11_20[i] == AA_TO_R11_20[j])
                within[i] += trans[i][j];
        }
    }
    // Four nibble positions encode the key. The other twelve contribute
    // a pair (missing, equal) with missing+equal <= 12. Its 91 possible
    // states need no score quantization: store the exact ordering.
    struct Law {
        double gain[20], lattice[91], expected, attainable;
        u8 gate[13][13];
        u16 stair[92];
        int rank(double v) const { return (int)(std::lower_bound(lattice, lattice + 91, v) - lattice); }
    };
    std::vector<Law> laws(Nf);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (i64 r = 0; r < Nf; r++) {
        int counts[20]{}, n = 0;
        for (i64 i = f_off[r]; i < f_off[r + 1]; ++i) {
            int x = f_aa[i];
            if (x < 20) {
                ++counts[x];
                ++n;
            }
        }
        if (!n)
            continue;
        auto& law = laws[r];
        double mean[20]{}, match = 0., collision = 0.;
        for (int i = 0; i < 20; ++i) {
            double p = double(counts[i]) / n;
            match += p * within[i];
            for (int j = 0; j < 20; ++j)
                mean[j] += p * trans[i][j];
        }
        for (int i = 0; i < 20; ++i) {
            law.gain[i] = std::log(trans[i][i] / mean[i]);
            double p = double(counts[i]) / n;
            for (int j = 0; j < 20; ++j)
                if (AA_TO_R11_20[i] == AA_TO_R11_20[j])
                    collision += p * mean[j];
        }
        double l1 = match > collision ? std::log(match / collision) : 0.;
        double l0 = match > collision ? std::log((1. - match) / (1. - collision)) : 0.;
        law.expected = match * l1 + (1. - match) * l0;
        law.attainable = l1;
        int k = 0;
        for (int m = 0; m <= 12; ++m)
            for (int h = 0; h <= 12 - m; ++h)
                law.lattice[k++] = l1 * h + l0 * (12 - m - h);
        std::sort(law.lattice, law.lattice + 91);
        for (int m = 0; m <= 12; ++m)
            for (int h = 0; h <= 12 - m; ++h)
                law.gate[m][h] = (u8)law.rank(l1 * h + l0 * (12 - m - h));
        // A query's evidence boundary is a staircase. At fixed h the
        // score does not decrease when a failure is removed. Removing
        // a success instead cannot increase it. Thus the first passing
        // h stays fixed or falls by one for each added missing letter.
        // This includes the one-past-end value for an impossible match.
        for (int rk = 0; rk <= 91; ++rk) {
            int h = 0;
            while (h <= 12 && law.gate[0][h] < rk) ++h;
            u16 state = (u16)h;
            for (int m = 1; m <= 12; ++m) {
                if (h && (h > 13 - m || law.gate[m][h - 1] >= rk)) {
                    --h;
                    state |= u16(1) << (m + 3);
                }
            }
            law.stair[rk] = state;
        }
    }
    constexpr int line_count = sizeof(lines) / sizeof(lines[0]);
    const int begin = std::clamp(std::abs(first_shape), 0, line_count);
    const bool require_expected = (first_shape > 0);
    const int finish = std::clamp(n_shapes, 1, line_count);
    const int n_lines = finish - std::min(begin, finish);
    // No scan reads a posting whose key occurs in no target. Targets shorter in all than the key space, and
    // than the queries, reach few keys: only those postings are built, in parallel over the frames. Such
    // targets are also too short for the sparse layout of the six trailing lines to pay (see `triples`
    // below), so the scan visits the same postings in the same order.
    const bool reachable_only = n_lines > 0 && t_offsets[Nt] < (i64)keys && t_offsets[Nt] < tot_f_aa;
    const bool track_orf_span = first_shape < 0 && n_fr == 3 && tot_f_aa > 0;
    const double ls = std::log(survival);
    auto step_log_orf = [&](double v) -> double {
        if (!std::isfinite(v))
            return ls;
        return ls + (v > 0.0 ? (v + std::log1p(std::exp(-v))) : std::log1p(std::exp(v)));
    };
    // The recurrence restarts at every stop, so its value depends on the length of the run alone.
    std::vector<double> run_value(n_fr == 3 ? (size_t)max_flen + 1 : 1, -INFINITY);
    bool finite_runs = true;
    for (size_t k = 1; k < run_value.size(); ++k) {
        run_value[k] = step_log_orf(run_value[k - 1]);
        finite_runs = finite_runs && std::isfinite(run_value[k]);
    }
    // With few reachable keys the prior is read at few codons and is evaluated there alone, unless the
    // reserve of weak anchors is to be estimated from all of them.
    bool prior_on_demand = reachable_only && n_fr == 3 && finite_runs;
    if (prior_on_demand && panel && !first_shape)
        for (i64 qi = 0; qi < Nq; qi += 2)
            if (panel[qi] < 0) prior_on_demand = false;
    std::vector<double> prior(prior_on_demand ? 0 : tot_f_aa, 0.);
    std::vector<i32> orf_span((track_orf_span && !prior_on_demand) ? (size_t)tot_f_aa : 0u, 0);
    if (n_fr == 3 && !prior_on_demand) {
        // Marginalize all stop-free placements containing each codon and
        // the observed evidence for shared ancestry. Normalize per nucleotide.
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8)
#endif
        for (i64 qi = 0; qi < Nq; qi += 2) {
            const int n = (int)(q_offsets[qi + 1] - q_offsets[qi]);
            if (qi + 1 >= Nq || n != q_offsets[qi + 2] - q_offsets[qi + 1])
                continue;
            std::vector<double> mx((size_t)n + 2, -INFINITY), tot((size_t)n + 2, 0);
            for (int s = 0; s < 2; ++s)
                for (int ph = 0; ph < 3; ++ph) {
                    auto d = f_off[(qi + s) * 3 + ph];
                    int m = (int)(f_off[(qi + s) * 3 + ph + 1] - d);
                    double l = -INFINITY, r = -INFINITY;
                    int l_run = 0, r_run = 0;
                    for (int k = 0; k < m; ++k) {
                        if (f_aa[d + k] < 20) {
                            ++l_run;
                            l = run_value[l_run];
                        } else {
                            l = -INFINITY;
                            l_run = 0;
                        }
                        prior[d + k] = l;
                        if (track_orf_span)
                            orf_span[(size_t)(d + k)] = l_run;
                    }
                    for (int k = m - 1; k >= 0; --k) {
                        if (f_aa[d + k] < 20) {
                            ++r_run;
                            r = run_value[r_run];
                        } else {
                            r = -INFINITY;
                            r_run = 0;
                        }
                        if (!std::isfinite(r)) {
                            if (track_orf_span)
                                orf_span[(size_t)(d + k)] = 0;
                            continue;
                        }
                        if (track_orf_span)
                            orf_span[(size_t)(d + k)] = orf_span[(size_t)(d + k)] + r_run - 1;
                        int at = ph + 3 * k, i = s ? n - 1 - at : at;
                        double a = (prior[d + k] + r - ls) +
                                   (assoc ? assoc[q_offsets[qi + s] + at] : 0.);
                        prior[d + k] = a;
                        for (int j = i; j < i + 3; ++j) {
                            if (a > mx[j]) {
                                tot[j] = tot[j] * std::exp(mx[j] - a) + 1;
                                mx[j] = a;
                            } else
                                tot[j] += std::exp(a - mx[j]);
                        }
                    }
                }
            for (int i = 0; i < n + 2; ++i)
                if (tot[i] > 0)
                    mx[i] += std::log(tot[i]);
            for (int s = 0; s < 2; ++s)
                for (int ph = 0; ph < 3; ++ph) {
                    auto d = f_off[(qi + s) * 3 + ph];
                    int m = (int)(f_off[(qi + s) * 3 + ph + 1] - d);
                    for (int k = 0; k < m; ++k) {
                        if (f_aa[d + k] >= 20)
                            continue;
                        int i = s ? n - 1 - (ph + 3 * k) : ph + 3 * k;
                        double b = std::min({mx[i], mx[i + 1], mx[i + 2]});
                        prior[d + k] +=
                            std::log((std::exp(b - mx[i]) + std::exp(b - mx[i + 1]) + std::exp(b - mx[i + 2])) /
                                     3) -
                            b;
                    }
                }
            if (panel && !first_shape && panel[qi] < 0) {
                // Normalize the placement mass over all possible codon starts
                // in this pair of strands. Its entropy-effective number is
                // sum(p)*exp(-sum(p*log(p))/sum(p)). Split that many weak
                // anchors between the two strands in proportion to their mass.
                // Estimate it once, *before* observing any library sequences.
                double mass[2]{}, entropy[2]{};
                for (int s = 0; s < 2; ++s) {
                    for (i64 i = f_off[3 * (qi + s)]; i < f_off[3 * (qi + s + 1)]; ++i) {
                        if (f_aa[i] >= 20) continue;
                        const double p = std::exp(prior[i]);
                        mass[s] += p;
                        entropy[s] -= p * prior[i];
                    }
                }
                const double sum = mass[0] + mass[1];
                const double multiplicity = sum ? std::exp((entropy[0] + entropy[1]) / sum) : 0.;
                for (int s = 0; s < 2; ++s) {
                    const double effective = mass[s] * multiplicity;
                    panel[qi + s] = std::max(1, (int)std::round(std::min(effective, (double)INT32_MAX)));
                }
            }
        }
    }

    const int N_BINS = dynamic_pow2_bins(n_threads);
    // Encode both coordinates in a word when possible. Otherwise use the
    // flat address and invert the frame boundaries, also for translated data.
    const u32 shift = bit_width_u32((u32)std::max(0, max_flen - 1));
    const u32 posmask = (u32)((1ull << shift) - 1);
    const bool direct_pos = shift + bit_width_u32((u32)(Nf - 1)) <= 32;
    std::vector<u32> owner;
    if (!direct_pos) {
        owner.resize(tot_f_aa);
        for (i64 i = 0; i < Nf; ++i) std::fill(owner.begin() + f_off[i], owner.begin() + f_off[i + 1], (u32)i);
    }
    struct Probe {
        u64 ctx;
        u32 j, line;
        u32 lo, hi;
    };
    // On a diagonal, prefix sums from the anchor to the running maximum
    // are visible to any later anchor before that maximum. As long as
    // those sums never went below zero, a second anchor can neither
    // find a larger forward peak nor a smaller backward trough. Equal
    // scores already belong to the earlier anchor. Four exact matches
    // leave at most four penalties of magnitude four inside the seed:
    // for smaller drop budgets a forced extension can cross a drawdown.
    int min_b62 = 0;
    for (int i = 0; i < 1024; ++i) min_b62 = std::min(min_b62, (int)b62_32[i]);
    int longest = 0;
    for (const auto& ln : lines) longest = std::max(longest, ln[2] + 1);
    const int worst_loss = -min_b62;
    const bool cover = xdrop >= worst_loss * (longest - 4);
    struct SpanHit { i32 target = -1, diagonal = 0, through = -1; };
    struct SeedCoord { u32 qi; i32 fp, tp; };
    struct ThrWork {
        std::vector<SpanHit> covers;
        std::vector<i32> seen_t, best_qp, best_tp, min_d, max_d;
        std::vector<i16> best_s;
        std::vector<u32> touched;
        std::vector<SeedCoord> target_seeds;
        std::vector<Probe> rows;
        std::vector<std::vector<std::pair<u32, Cand>>> bins;
    };
    std::vector<ThrWork> twork(n_threads);
    for (auto& s : twork) {
        s.covers.resize(Nf);
        s.seen_t.assign(Nq, -1);
        s.best_s.resize(Nq);
        s.best_qp.resize(Nq);
        s.best_tp.resize(Nq);
        s.min_d.resize(Nq);
        s.max_d.resize(Nq);
        s.bins.resize((size_t)N_BINS);
    }
    std::vector<u64> qwords(reachable_only ? 0 : tot_f_aa);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (i64 r = 0; r < (reachable_only ? 0 : Nf); r++) {
        i64 d = f_off[r];
        const u8* p = f_aa.data() + d;
        int n = (int)(f_off[r + 1] - d);
        if (n < 5)
            continue;
        u64 ctx = ctx_first(p, n, 14);
        for (int i = 0; i < n - 4; ++i) {
            ctx = ctx_roll(ctx, p, (i64)i + 11, n, 14);
            qwords[d + i] = ctx;
        }
    }
#if defined(PARALLAX_X86_RUNTIME_AVX2)
    const bool wide_probes = cpu_supports_avx2_runtime();
#endif
#if defined(PARALLAX_X86_RUNTIME_AVX512)
    const WindowScores ws(b62_32);
    const bool permute = wide_probes && has_byte_permute();
    // When cover is valid the forced part of every seed fits within
    // the drawdown tolerance. The vector stop thus includes that part.
    const bool use_window = permute && cover && xdrop <= UINT8_MAX;
    const bool count_probes =
        wide_probes && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vpopcntdq");
#endif
    // Target length opportunities are global; partitioning the same
    // index must not affect any projection, even at an exact threshold.
    const double* rem = target_starts;
    // Build each posting list once. All projections address the same
    // physical targets; reductions take the largest score and, at equality,
    // the lexicographically first (query, target) anchor.
    using Span = std::pair<u32, u32>;
    std::vector<Span> runs((size_t)n_lines * keys);
    std::vector<u32> tables[line_count];
    std::vector<u64> contexts[line_count];
    u64 omit[line_count]{};
    u32 holes_by_line[line_count]{};
    // A segment of length l has m-l+1 query starts, rem[l] target
    // starts, and l-c subwindows long enough for this projection.
    auto place = [&](int c) {
        std::vector<double> placement((size_t)max_flen + 1);
        double D = 0, H = 0, C = 0, J = 0;
        for (int l = c + 1; l <= max_flen; ++l) {
            H += rem[l];
            D += H;
            J += (l - c) * rem[l];
            C += J;
            placement[l] = D > 0 ? std::log(((l - c) * rem[c + 1] / eligible[c + 1]) * (D / C)) + penalty : 0.;
        }
        return placement;
    };
    auto omit_of = [&](int sh) -> u64 {
        return (15ULL << 16) | (15ULL << (4 * (4 + lines[sh][0]))) | (15ULL << (4 * (4 + lines[sh][1]))) |
               (15ULL << (4 * (4 + lines[sh][2])));
    };
    // Postings of frame r on line sh, in order: add(key, i, ctx, target, valid). `only`, when given, marks the
    // keys wanted. prior_at(i, span) is the prior of codon i and sets the length of its open reading frame.
    auto postings = [&](i64 r, int sh, const double* placement, const u8* only, auto prior_at, auto add) {
        const int a = lines[sh][0], b = lines[sh][1], c = lines[sh][2];
        i64 d = f_off[r];
        const u8* p = f_aa.data() + d;
        int n = (int)(f_off[r + 1] - d);
        const auto& law = laws[r];
        const double* gain = law.gain;
        const double available = require_expected ? law.expected : law.attainable;
        for (int i = 0; i < n - c; ++i) {
            const u32 key = key4(p + i, a, b, c);
            if (key == keys || (only && !only[key])) continue;
            int span = 0;
            const double pri = prior_at(i, span);
            const int eff_l = (track_orf_span && span > c) ? std::min(n, span) : n;
            const double extra = gain[p[i]] + gain[p[i + a]] + gain[p[i + b]] + gain[p[i + c]] - placement[eff_l];
            u64 ctx = 0;
            if (only) {
                for (int o = -4; o < 12; ++o) ctx = ctx_roll(ctx, p, (i64)i + o, n, 14);
            } else ctx = qwords[d + i];
            const int valid = 12 - tally(mark_unknown(ctx));
            if (pri + extra + valid * available < 0) continue;
            add(key, (u32)i, ctx, -pri - extra, valid);
        }
    };
    auto stored = [&](i64 r) {
        const i64 d = f_off[r];
        return [&, d](int i, int& span) -> double {
            if (track_orf_span) span = orf_span[(size_t)(d + i)];
            return prior[d + i];
        };
    };
    auto tagged = [&](i64 r, int sh, u64 ctx, double target, int valid) -> u64 {
        const int sb = 4 * (4 + lines[sh][0]), sc2 = 4 * (4 + lines[sh][1]), sd = 4 * (4 + lines[sh][2]);
        const Law& law = laws[r];
        const u32 code = law.stair[law.rank(target)];
        const u32 missing = 12 - valid;
        const u32 steps = code >> 4;
        const u32 h = (code & 15) - (u32)__builtin_popcount(steps & ((1u << missing) - 1));
        const u32 tail = steps >> missing;
        const u64 tag =
            (u64(h) << 16) | (u64(tail & 15) << sb) | (u64((tail >> 4) & 15) << sc2) | (u64(tail >> 8) << sd);
        return (ctx & ~omit[sh - begin]) | tag;
    };
    auto address = [&](u32 r, u32 i) -> u32 { return direct_pos ? ((r << shift) | i) : (u32)(f_off[r] + i); };
    // Turn counts into ranges and make room for them.
    auto allot = [&](int line) {
        auto* ranges = runs.data() + (size_t)line * keys;
        u32 total = 0, hole_cnt = 0;
        for (u32 k = 0; k < keys; ++k) {
            const u32 n = ranges[k].second;
            ranges[k] = {total, total};
            total += n;
            hole_cnt += (n == 0);
        }
        holes_by_line[line] = hole_cnt;
        tables[line].resize(total);
        // The final eight-lane load may read seven unused words.
        contexts[line].resize((size_t)total + 7);
    };
    if (reachable_only) {
        std::vector<u8> wanted((size_t)n_lines * keys, 0);
        std::vector<double> placements[line_count];
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1)
#endif
        for (int line = 0; line < n_lines; ++line) {
            const int* ln = lines[begin + line];
            placements[line] = place(ln[2]);
            omit[line] = omit_of(begin + line);
            u8* want = wanted.data() + (size_t)line * keys;
            for (i64 ti = 0; ti < Nt; ++ti) {
                const u8* t = t_aa_flat + t_offsets[ti];
                const int n = (int)(t_offsets[ti + 1] - t_offsets[ti]);
                for (int j = 0; j < n - ln[2]; ++j) {
                    const u32 key = key4(t + j, ln[0], ln[1], ln[2]);
                    if (key != keys) want[key] = 1;
                }
            }
        }
        // The prior of the pair of strands at qi, evaluated where it is read. Same arithmetic, in the same
        // order, as the full evaluation above.
        struct PairPrior {
            i64 qi = 0, base = 0, off[6]{};
            int n = 0;
            bool paired = false;
            std::vector<i32> left, right;
            std::vector<double> total;
            std::vector<u8> summed;
        };
        auto open_pair = [&](i64 qi, PairPrior& w) {
            w.qi = qi;
            w.n = (int)(q_offsets[qi + 1] - q_offsets[qi]);
            w.paired = qi + 1 < Nq && w.n == q_offsets[qi + 2] - q_offsets[qi + 1];
            if (!w.paired) return;
            w.base = f_off[3 * qi];
            w.left.resize(2 * (size_t)w.n);
            w.right.resize(2 * (size_t)w.n);
            w.total.resize((size_t)w.n + 2);
            w.summed.assign((size_t)w.n + 2, 0);
            const u8* aa = f_aa.data() + w.base;
            for (int f = 0; f < 6; ++f) {
                const i64 d = w.off[f] = f_off[3 * qi + f] - w.base;
                const int m = (int)(f_off[3 * qi + f + 1] - f_off[3 * qi + f]);
                int run = 0;
                for (int k = 0; k < m; ++k) w.left[d + k] = run = aa[d + k] < 20 ? run + 1 : 0;
                run = 0;
                for (int k = m - 1; k >= 0; --k) w.right[d + k] = run = aa[d + k] < 20 ? run + 1 : 0;
            }
        };
        auto evidence = [&](const PairPrior& w, int f, int k) -> double {
            const i64 e = w.off[f] + k;
            return (run_value[w.left[e]] + run_value[w.right[e]] - ls) +
                   (assoc ? assoc[q_offsets[w.qi + f / 3] + f % 3 + 3 * k] : 0.);
        };
        auto total = [&](PairPrior& w, int j) -> double {
            if (w.summed[j]) return w.total[j];
            double mx = -INFINITY, tot = 0;
            for (int f = 0; f < 6; ++f) {
                // The codon of frame f that covers nucleotide j starts in [from, from + 2].
                const int from = f < 3 ? j - 2 : w.n - 1 - j;
                const int at = from + ((f % 3 - from) % 3 + 3) % 3;
                if (at < 0 || at >= w.n || !w.left[w.off[f] + at / 3]) continue;
                const double a = evidence(w, f, at / 3);
                if (a > mx) {
                    tot = tot * std::exp(mx - a) + 1;
                    mx = a;
                } else
                    tot += std::exp(a - mx);
            }
            if (tot > 0) mx += std::log(tot);
            w.summed[j] = 1;
            return w.total[j] = mx;
        };
        // Consecutive blocks of frames, cut between pairs of strands. Laid out in block order, every key keeps
        // its postings in frame order.
        struct Posting { u64 ctx; u32 key, at; };
        const i64 unit = n_fr == 3 ? 6 : 1;
        const i64 n_blocks = std::min<i64>((Nf + unit - 1) / unit, 4 * (i64)n_threads);
        std::vector<i64> edge((size_t)n_blocks + 1, 0);
        for (i64 k = 1; k < n_blocks; ++k)
            edge[k] = (std::lower_bound(f_off.begin(), f_off.end() - 1, tot_f_aa * k / n_blocks) - f_off.begin()) / unit * unit;
        edge[n_blocks] = Nf;
        std::vector<std::vector<Posting>> found((size_t)n_blocks * n_lines);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (i64 blk = 0; blk < n_blocks; ++blk) {
            PairPrior w;
            for (i64 r = edge[blk]; r < edge[blk + 1]; ++r) {
                const int f = (int)(r % 6);
                if (prior_on_demand && !f) open_pair(r / 3, w);
                auto known = stored(r);
                auto prior_at = [&](int k, int& span) -> double {
                    if (!prior_on_demand) return known(k, span);
                    if (!w.paired) return 0.;
                    const int at = f % 3 + 3 * k, i = f < 3 ? at : w.n - 1 - at;
                    const double m0 = total(w, i), m1 = total(w, i + 1), m2 = total(w, i + 2);
                    double b = std::min({m0, m1, m2});
                    double v = evidence(w, f, k);
                    v += std::log((std::exp(b - m0) + std::exp(b - m1) + std::exp(b - m2)) / 3) - b;
                    span = w.left[w.off[f] + k] + w.right[w.off[f] + k] - 1;
                    return v;
                };
                for (int line = 0; line < n_lines; ++line) {
                    auto& out = found[(size_t)blk * n_lines + line];
                    postings(r, begin + line, placements[line].data(), wanted.data() + (size_t)line * keys, prior_at,
                             [&](u32 key, u32 i, u64 ctx, double target, int valid) {
                                 out.push_back({tagged(r, begin + line, ctx, target, valid), key, address((u32)r, i)});
                             });
                }
            }
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1)
#endif
        for (int line = 0; line < n_lines; ++line) {
            auto* ranges = runs.data() + (size_t)line * keys;
            for (i64 blk = 0; blk < n_blocks; ++blk)
                for (const auto& e : found[(size_t)blk * n_lines + line]) ++ranges[e.key].second;
            allot(line);
            for (i64 blk = 0; blk < n_blocks; ++blk) {
                auto& v = found[(size_t)blk * n_lines + line];
                for (const auto& e : v) {
                    const u32 position = ranges[e.key].second++;
                    contexts[line][position] = e.ctx;
                    tables[line][position] = e.at;
                }
                std::vector<Posting>().swap(v);
            }
        }
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1)
#endif
        for (int sh = begin; sh < finish; ++sh) {
            const int line = sh - begin;
            auto* ranges = runs.data() + (size_t)line * keys;
            auto& hot = tables[line];
            const std::vector<double> placement = place(lines[sh][2]);
            omit[line] = omit_of(sh);
            for (i64 r = 0; r < Nf; ++r)
                postings(r, sh, placement.data(), nullptr, stored(r),
                         [&](u32 key, u32, u64, double, int) { ++ranges[key].second; });
            allot(line);
            for (i64 r = 0; r < Nf; ++r)
                postings(r, sh, placement.data(), nullptr, stored(r),
                         [&](u32 key, u32 i, u64 ctx, double target, int valid) {
                             const u64 word = tagged(r, sh, ctx, target, valid);
                             const u32 position = ranges[key].second++;
                             contexts[line][position] = word;
                             hot[position] = address((u32)r, i);
                         });
        }
    }
#if defined(PARALLAX_X86_RUNTIME_AVX512)
    SparseProbe direct;
    // A single direct probe replaces the per-posting loop when the
    // packed list occupies at most one screen word per possible key.
    if (permute && count_probes && begin == 0 && finish == 1 && tables[0].size() <= keys)
        direct.build(runs.data(), contexts[0]);
#endif
    TripleSets triples;
    if (begin == 1 && finish == line_count) {
        // Thread-count-independent cost model: estimate empty windows under
        // independent uniform lookups so scan layout and output are bit-exact
        // across 1, 8, 60, 64, and 128 threads.
        double empty = 1.0;
        for (int s = 0; s < finish - begin; ++s) {
            empty *= double(holes_by_line[s]) / double(keys);
        }
        const double saved_per_res = double(finish - begin) * empty - 2.0;
        if (saved_per_res > 0.0 && Nt > 0 &&
            double(t_offsets[Nt]) * saved_per_res > double(finish - begin) * double(keys) * 4.0) {
            triples.build(runs);
        }
    }
    {
        constexpr i64 T_CHUNK = 32768;
        // The six remaining lines form three pairs, intersecting the
        // direct line at 1, 2 or 4. For dense postings stream one family
        // at a time to keep its contexts and frame offsets cache-resident.
        // The sparse triple lookup shares a window over all six instead.
        constexpr int group_size = (line_count - 1) / (sizeof(lines[0]) / sizeof(lines[0][0]));
        const int part = (triples.a.empty() && begin == 1 && finish == line_count) ? group_size : line_count;
        int pass = begin;
        for (i64 t_lo = 0; t_lo < Nt;) {
            i64 t_hi = std::min(Nt, t_lo + T_CHUNK);
            // Reuse one bounded set of bins for every projection group.
            const bool limited = previous || Nq * (t_hi - t_lo) > capacity;
            std::atomic<i64> room{capacity};
            for (auto& tw : twork)
                for (auto& bin : tw.bins)
                    bin.clear();
#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                auto& tw = twork[tid];
                auto& rows = tw.rows;
                auto& touched = tw.touched;
                std::fill(tw.seen_t.begin(), tw.seen_t.end(), -1);
                std::fill(tw.covers.begin(), tw.covers.end(), SpanHit{});
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
                for (i64 ti = t_lo; ti < t_hi; ++ti) {
                    if (limited && room.load(std::memory_order_relaxed) < 0) continue;
                    const i64 prev = previous ? previous[ti] : ti;
                    if (tie[prev] < tie[ti]) continue;
                    const u8* t = t_aa_flat + t_offsets[ti];
                    int n = (int)(t_offsets[ti + 1] - t_offsets[ti]);
                    if (n < 5)
                        continue;
                    touched.clear();
                    tw.target_seeds.clear();
                    u64 ctx = ctx_first(t, n, 15);
                    // Bound the scratch footprint also for a single very long target.
                    const int tile = 256;
                    for (int base = 0; base < n - 4;) {
                        const int last = base + std::min(tile, n - 4 - base);
                        size_t tail = 0;
                        if (rows.size() < (size_t)tile * line_count) rows.resize((size_t)tile * line_count);
                        u8 flags[tile];
#if defined(PARALLAX_X86_RUNTIME_AVX512)
                        if (permute && !triples.a.empty()) {
                            tail = triples.probe_all<tile>(t, n, base, last, runs.data(), rows.data());
                        } else if (!direct.screen.empty()) {
                            tail = direct.probe<tile>(t, n, base, last, runs.data(), omit[0], rows.data());
                        } else
#endif
                        {
                            if (!triples.a.empty()) triples.probe<tile>(t + base, n - base, last - base, flags);
                            for (int j = base; j < last; ++j) {
                                ctx = ctx_roll(ctx, t, (i64)j + 11, n, 15);
                                if (!triples.a.empty() && !flags[j - base]) continue;
                                const u8* p = t + j;
                                auto push = [&](u32 b, u32 key) {
                                    const u32 k = b * keys + key;
                                    const auto& range = runs[k];
                                    if (!contexts[b].empty()) __builtin_prefetch(contexts[b].data() + range.first);
                                    rows[tail] = {ctx, (u32)j, b, range.first, range.second};
                                    tail += (range.first != range.second);
                                };
                                if (part == line_count && begin == 1 && finish == line_count && n - j >= 8 &&
                                    !(mark_unknown(ctx) & 0x0000888888880000ULL)) {
                                    // All eight positions are canonical. Share products
                                    // across the six lines of this target window.
                                    const u32 x = p[0] * 8000;
                                    const u32 y = x + p[1] * 400;
                                    const u32 z = x + p[2] * 400;
                                    push(0, y + p[3] * 20 + p[7]);
                                    push(1, y + p[5] * 20 + p[6]);
                                    push(2, z + p[3] * 20 + p[5]);
                                    push(3, z + p[6] * 20 + p[7]);
                                    push(4, x + p[3] * 400 + p[4] * 20 + p[6]);
                                    push(5, x + p[4] * 400 + p[5] * 20 + p[7]);
                                } else if (begin == 0 && finish == 1) {
                                    const u32 key = key4(p, 1, 2, 4);
                                    if (key != keys) push(0, key);
                                } else {
                                    for (int sh = pass; sh < std::min(pass + part, finish); ++sh) {
                                        if (n - j <= lines[sh][2]) continue;
                                        const u32 key = key4(p, lines[sh][0], lines[sh][1], lines[sh][2]);
                                        if (key != keys) push(sh - begin, key);
                                    }
                                }
                            }
                        }
                        base = last;
                        auto apply = [&](const Probe& row, size_t k) {
                            const u32 j = row.j;
                            const auto v = tables[row.line][k];
                            const int c = lines[begin + row.line][2];
                            const u32 fi = direct_pos ? v >> shift : owner[v];
                            const u32 qi = n_fr == 1 ? fi : fi / 3;
                            const int fp = direct_pos ? (int)(v & posmask) : (int)(v - f_off[fi]);
                            auto& memo = tw.covers[fi];
                            const int diag = fp - (int)j;
                            if (cover && memo.target == ti && memo.diagonal == diag && memo.through >= (int)j)
                                return;
                            int fl = (int)(f_off[fi + 1] - f_off[fi]);
                            const u8* p = f_aa.data() + f_off[fi];
                            int end_tp;
                            memo.target = (int)ti;
                            memo.diagonal = diag;
                            int sc;
#if defined(PARALLAX_X86_RUNTIME_AVX512)
                            const i64 q_at = f_off[fi] + fp, t_at = t_offsets[ti] + j;
                            if (use_window && q_at >= 32 && t_at >= 32 && tot_f_aa - q_at >= 32 &&
                                t_offsets[Nt] - t_at >= 32) {
                                sc = walk_window(f_aa.data(), q_at, t_aa_flat, t_at, std::min(fl - fp, n - (int)j),
                                                 std::min(fp, (int)j), xdrop, b62_32, ws, memo.through);
                                memo.through += (int)j;
                            } else
#endif
                                sc = ungapped_xdrop_s1_end(p, fl, fp, t, n, j, c + 1, xdrop, b62_32, end_tp,
                                                           cover ? &memo.through : nullptr);
                            if (sc < min_ungap)
                                return;
                            tw.target_seeds.push_back({qi, (i32)fp, (i32)j});
                            i16 s = (i16)std::min(32767, sc);
                            if (part >= finish - begin) {
                                if (sc < kth_thr[qi])
                                    return;
                                if (s == kth_thr[qi] && tie[ti] > kth_tie[qi]) return;
                            }
                            int qp = fp * n_fr + (int)(fi % n_fr);
                            if (tw.seen_t[qi] != ti) {
                                tw.seen_t[qi] = (i32)ti;
                                touched.push_back(qi);
                            } else if (s < tw.best_s[qi] ||
                                       (s == tw.best_s[qi] &&
                                        (qp > tw.best_qp[qi] ||
                                         (qp == tw.best_qp[qi] && (int)j >= tw.best_tp[qi]))))
                                return;
                            tw.best_s[qi] = s;
                            tw.best_qp[qi] = qp;
                            tw.best_tp[qi] = (i32)j;
                        };
                        // Stage the positions whose context passed, then
                        // consume them in the same order. One tile of scratch
                        // is enough even for unbounded posting runs: flush
                        // before reusing a slot. The diagonal memo sees the
                        // same anchors as in an immediate extension.
                        struct Pending {
                            u32 row, offset;
                        };
                        Pending pending[tile * line_count];
                        size_t count = 0;
                        auto flush = [&] {
                            for (size_t v = 0; v < count; ++v) {
                                const auto hit = pending[v];
                                apply(rows[hit.row], hit.offset);
                            }
                            count = 0;
                        };
                        auto accept = [&](const Probe& row, size_t k) {
                            __builtin_prefetch(tables[row.line].data() + k);
                            pending[count++] = {(u32)(&row - rows.data()), (u32)k};
                            if (count == tile * line_count) flush();
                        };
                        auto scalar = [&](const Probe& row) {
                            const u32 line = row.line;
                            const Span range{row.lo, row.hi};
                            const auto& words = contexts[line];
                            const auto* shape = lines[begin + line];
                            const u64 mask = mark_unknown(row.ctx);
                            if (mask == 0) {
                                for (u32 i = range.first; i < range.second; ++i) {
                                    const u64 word = words[i];
                                    const int eq = tally(mark_equal((word ^ row.ctx) | omit[line]));
                                    if (eq >= (int)((word >> 16) & 15))
                                        accept(row, i);
                                }
                            } else {
                                const int sb = 4 * (4 + shape[0]), sc2 = 4 * (4 + shape[1]);
                                const int sd = 4 * (4 + shape[2]);
                                for (u32 i = range.first; i < range.second; ++i) {
                                    const u64 word = words[i];
                                    const int eq = tally(mark_equal((word ^ row.ctx) | omit[line]));
                                    const int extra = tally(mask & ~mark_unknown(word));
                                    const u32 steps = (u32)(((word >> sb) & 15) | (((word >> sc2) & 15) << 4) |
                                                            (((word >> sd) & 15) << 8));
                                    const int drop = __builtin_popcount(steps & ((1u << extra) - 1));
                                    if (eq + drop >= (int)((word >> 16) & 15)) accept(row, i);
                                }
                            }
                        };
#if defined(PARALLAX_X86_RUNTIME_AVX512)
                        if (count_probes) {
                            context_rows(rows.data(), tail, contexts, omit, accept, scalar);
                            flush();
                            continue;
                        }
#endif
#if defined(PARALLAX_X86_RUNTIME_AVX2)
                        if (wide_probes) {
                            extend_rows(rows.data(), tail, contexts, omit, accept, scalar);
                            flush();
                            continue;
                        }
#endif
                        for (size_t v = 0; v < tail; ++v) scalar(rows[v]);
                        flush();
                    }
                    if (touched.empty()) continue;
                    i64 added = (i64)touched.size();
                    if (limited) {
                        for (i64 j = prev; j != ti; j = previous[j]) added += (i64)touched.size();
                        if (room.fetch_sub(added, std::memory_order_relaxed) < added) continue;
                    }
                    // The minimum tie rank dominates every copy, so pruning
                    // before expansion cannot hide an eligible physical row.
                    for (u32 qi : touched) {
                        const i32 b_fp = tw.best_qp[qi] / n_fr;
                        const i32 b_tp = tw.best_tp[qi];
                        const i32 d_anc = b_tp - b_fp;
                        tw.min_d[qi] = d_anc;
                        tw.max_d[qi] = d_anc;
                    }
                    for (const auto& sh_c : tw.target_seeds) {
                        if (tw.seen_t[sh_c.qi] != (i32)ti) continue;
                        const i32 b_fp = tw.best_qp[sh_c.qi] / n_fr;
                        const i32 b_tp = tw.best_tp[sh_c.qi];
                        if ((sh_c.fp <= b_fp && sh_c.tp <= b_tp) || (sh_c.fp >= b_fp && sh_c.tp >= b_tp)) {
                            const i32 d_sh = sh_c.tp - sh_c.fp;
                            if (d_sh < tw.min_d[sh_c.qi]) tw.min_d[sh_c.qi] = d_sh;
                            if (d_sh > tw.max_d[sh_c.qi]) tw.max_d[sh_c.qi] = d_sh;
                        }
                    }
                    for (u32 qi : touched) {
                        auto& bin = tw.bins[qi & (N_BINS - 1)];
                        i64 j = ti;
                        do {
                            bin.push_back({qi, {(i32)j, tw.best_s[qi], tw.best_qp[qi], tw.best_tp[qi], tw.min_d[qi], tw.max_d[qi]}});
                            j = previous ? previous[j] : ti;
                        } while (j != ti);
                    }
                }
            }
            // Return a replay request, never a truncated result. The
            // caller will retry smaller batches or grow a single query.
            if (limited && room.load(std::memory_order_relaxed) < 0) return -1;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
            for (int b = 0; b < N_BINS; ++b) {
                for (int t = 0; t < n_threads; ++t)
                    for (const auto& kv : twork[t].bins[b])
                        global_cands[kv.first].push_back(kv.second);
                for (i64 qi = b; qi < Nq; qi += N_BINS) {
                    auto& vec = global_cands[(size_t)qi];
                    const size_t split = retained[qi];
                    if (vec.size() == split) continue;
                    if (pass > begin) {
                        // Different projection passes can nominate the same
                        // target. Keep its best score/first anchor AND union
                        // colinear [d_min, d_max] seed-diagonal envelopes.
                        auto lo = vec.begin() + split;
                        std::sort(lo, vec.end(), [](const Cand& a, const Cand& b) {
                            if (a.t_idx != b.t_idx) return a.t_idx < b.t_idx;
                            if (a.score != b.score) return a.score > b.score;
                            if (a.q_pos != b.q_pos) return a.q_pos < b.q_pos;
                            return a.t_pos < b.t_pos;
                        });
                        auto dst_it = lo;
                        for (auto it = lo; it != vec.end(); ) {
                            Cand best = *it++;
                            const i32 fp0 = best.q_pos / n_fr, tp0 = best.t_pos;
                            while (it != vec.end() && it->t_idx == best.t_idx) {
                                const Cand& src = *it++;
                                const i32 fp1 = src.q_pos / n_fr, tp1 = src.t_pos;
                                if ((fp1 <= fp0 && tp1 <= tp0) || (fp1 >= fp0 && tp1 >= tp0)) {
                                    if (src.d_min < best.d_min) best.d_min = src.d_min;
                                    if (src.d_max > best.d_max) best.d_max = src.d_max;
                                }
                            }
                            *dst_it++ = best;
                        }
                        vec.erase(dst_it, vec.end());
                    }
                    if (pass + part < finish) continue;
                    if (part < finish - begin) {
                        vec.erase(std::remove_if(vec.begin() + split, vec.end(), [&](const Cand& c) {
                            return c.score < kth_thr[qi] || (c.score == kth_thr[qi] && tie[c.t_idx] > kth_tie[qi]);
                        }), vec.end());
                    }
                    const int reserve = panel ? std::max(1, panel[qi]) : top_k;
                    if ((int)vec.size() >= reserve && (!floor || kth_thr[qi] < floor[qi])) {
                        std::nth_element(vec.begin(), vec.begin() + (reserve - 1), vec.end(), cmp_cand);
                        const Cand cut = vec[reserve - 1];
                        if (floor && cut.score >= floor[qi]) {
                            // A full score tie at the floor belongs to the output.
                            // Once k such hits are present no weaker hit can enter.
                            kth_thr[qi] = floor[qi];
                            kth_tie[qi] = UINT32_MAX;
                            vec.erase(std::remove_if(vec.begin() + reserve, vec.end(), [&](const Cand& c) {
                                return c.score < floor[qi];
                            }), vec.end());
                        } else {
                            vec.resize(reserve);
                            kth_thr[qi] = cut.score;
                            kth_tie[qi] = tie[cut.t_idx];
                        }
                    }
                    retained[qi] = vec.size();
                }
            }
            if (pass + part < finish) {
                // Prior tiles end at retained[qi]. Charge the new suffix
                // only after merging duplicates: a single query can fill
                // every target, but must not pay once per projection.
                if (limited) {
                    i64 added = 0;
                    for (i64 qi = 0; qi < Nq; ++qi) added += global_cands[qi].size() - retained[qi];
                    if (added > capacity) return -1;
                }
                pass += part;
            } else {
                if (t_hi < Nt && std::accumulate(retained.begin(), retained.end(), i64(0)) > capacity) return -1;
                t_lo = t_hi;
                pass = begin;
            }
        }
    }

    std::vector<i64> row_off((size_t)Nq + 1, 0);
    for (i64 qi = 0; qi < Nq; ++qi)
        row_off[(size_t)qi + 1] =
            row_off[(size_t)qi] + (i64)global_cands[(size_t)qi].size();
    if (row_off.back() > capacity) return row_off.back();

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 32)
#endif
    for (i64 qi = 0; qi < Nq; ++qi) {
        auto& vec = global_cands[(size_t)qi];
        int cnt = (int)vec.size();
        std::sort(vec.begin(), vec.end(), cmp_cand);
        out_counts[qi] = cnt;
        i32* dst_t = out_t_idx + row_off[(size_t)qi];
        i16* dst_s = out_scores + row_off[(size_t)qi];
        i32* dst_p = out_qpos + row_off[(size_t)qi];
        i32* dst_tp = out_tpos + row_off[(size_t)qi];
        i32* dst_dmin = out_dmin ? (out_dmin + row_off[(size_t)qi]) : nullptr;
        i32* dst_dmax = out_dmax ? (out_dmax + row_off[(size_t)qi]) : nullptr;
        for (int k = 0; k < cnt; ++k) {
            dst_t[k] = vec[(size_t)k].t_idx;
            dst_s[k] = vec[(size_t)k].score;
            dst_p[k] = vec[(size_t)k].q_pos;
            dst_tp[k] = vec[(size_t)k].t_pos;
            if (dst_dmin) dst_dmin[k] = vec[(size_t)k].d_min;
            if (dst_dmax) dst_dmax[k] = vec[(size_t)k].d_max;
        }
    }
    return row_off.back();
}

// Column likelihoods under a reversible shared ancestor. Every tested target
// and all its identical copies are withheld. At no point can the profile see
// targets retrieved for a different input sequence, strand or contig window.
struct PosteriorColumn {
    double odds[20]{};
    size_t observed = 0;
};

// Normalize a prediction about a target's length against all physical
// targets in the database. The affinity is the squared Bhattacharyya
// coefficient of two Poisson count laws. Work relative to the closest
// available length, even when the source is much longer than all targets.
// Pair-intrinsic length affinity uses exp(-d*d) directly with zero DB-empirical
// pooling, so bitscores remain strictly invariant to unrelated database targets.
extern "C" void fast_cpu_length_normalizer(i64, const i64*, const i64*, i64 m, const i64*, double* out) {
    if (m > 0 && out) std::fill_n(out, m, 0.0);
}

// If an HSP occupies w of n sites, there are n-w+1 possible left offsets.
// Under a common placement fraction, counts of left and right overhangs
// are binomial with a uniform mixing law. The marginal offset is uniform;
// integrating over that fraction twice gives the predictive likelihood
// ratio B(l+a+1,r+b+1) / [B(l+1,r+1) B(a+1,b+1)].
struct Placement {
    i64 left, right;
    double inverse;
    static double factorial(i64 n) {
        static const std::vector<double> table = [] {
            std::vector<double> t(size_t(UINT16_MAX)+1);
            for (size_t i = 1; i < t.size(); ++i) t[i] = t[i-1] + std::log((double)i);
            return t;
        }();
        if ((size_t)n < table.size()) return table[n];
        // First corrected Stirling term; the omitted 1/(360 n^3) term is
        // below roundoff outside this table. Avoid a shared signgam.
        constexpr double tau = 6.283185307179586476925286766559;
        return n*(std::log((double)n)-1.) + .5*std::log(tau*n) + 1./(12.*n);
    }
    static double minus_beta(i64 a, i64 b) {
        return factorial(a+b+1) - factorial(a) - factorial(b);
    }
    Placement(i64 a, i64 b) : left(a), right(b), inverse(minus_beta(a,b)) {}
    double predict(const Placement& p) const {
        return std::exp(inverse+p.inverse-minus_beta(left+p.left,right+p.right));
    }
};


// Store a visited residue and the backward displacement in a byte. Large
// displacements use one or more skip codes. Entries that do not fit use
// an explicit sentinel, then the scorer does the original exact trace.
struct BackwardPaths {
    const i64* start;
    static constexpr u8 skip = 254;
    static i64 save(const Path& path, int previous, u8* data, i64 capacity, std::atomic<i64>& cursor) {
        if (path.empty()) return -1;
        i64 needed = path.size();
        int i = previous;
        for (auto p : path) {
            if (p.a >= 32 || p.i > i) return -1;
            needed += (i - p.i) / 7;
            i = p.i;
        }
        // A cache miss merely replays the same deterministic trace. The
        // allocation order can never influence any floating-point reduction.
        const i64 begin = cursor.fetch_add(needed, std::memory_order_relaxed);
        if (capacity - begin < needed) return -1;
        i64 at = begin;
        for (auto p : path) {
            int d = previous - p.i;
            for (; d >= 7; d -= 7) data[at++] = skip;
            data[at++] = (u8)((d << 5) | p.a);
            previous = p.i;
        }
        return begin;
    }
    template<class F> bool visit(i64 k, const i32* hit, const u8* data, F&& consume) const {
        if (!start || start[k] < 0) return false;
        i64 at = start[k];
        int i = hit[1];
        for (int n = hit[5] + hit[6]; n > 0;) {
            const u8 word = data[at++];
            i -= word >> 5;
            if (word != skip) {
                consume(Aligned{i, (u8)(word & 31)});
                --n;
            }
        }
        return true;
    }
};

// Redundant observations of a residue at one site constitute a single
// state. If donor j is informative with probability w_j, the probability
// of observing the state is 1 - product_j(1-w_j). Keeping certain events
// separately permits exact leave-one-out even for a unit vote.
struct ResidueVotes {
    double empty[20]{};
    u32 sure[20]{};
    u32 observed = 0;
    void add(int y, double miss_log, bool certain) {
        ++observed;
        empty[y] += miss_log;
        sure[y] += (u32)certain;
    }
    double contribution(int y, double self) const {
        if (!self || sure[y] > (u32)(self == 1.)) return 0.;
        if (self == 1.) return std::exp(empty[y]);
        return self * std::exp(std::min(0., empty[y] - std::log1p(-self)));
    }
    void accumulate(double* odds, const double* lr) const {
        for(int a=0; a<20; ++a) {
            const double w = sure[a] ? 1. : -std::expm1(empty[a]);
            if (w > 0.)
                for(int j=0; j<20; ++j) odds[j] += w*lr[20*a+j];
        }
    }
};
struct ColumnVote : ResidueVotes {
    // Every letter contributes at most once. Products of 20 bounded
    // half-step likelihoods fit in double, including unnormalized ones.
    double post[20]{};
    u64 known = 0;
    double saved[2][40]{};
    void prepare(const double* lr, const double* lpi) {
        accumulate(post, lr);
        for (int j=0; j<20; ++j) post[j] = std::exp(lpi[j] + post[j]);
    }
};
extern "C" void fast_cpu_peer_delta(i64 ns, const i64* starts, const i32* pt, const i32* qp, const i32* tp,
                                    const i64* qo, const u8* qa, int stride, const i64* to, const u8* ta,
                                    int band, int go, int ge, int fs, int stop_pen, const double* model,
                                    const double* excess, double* result, const double*, double* update,
                                    const i32* hits, const i64* starts_data, const u8* packed,
                                    const i32* bands = nullptr) {
    const double* root = model;
    const double* lr = model + 400;
    const double* pair = model + 800;
    const double* lpi = model + 1200;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        TraceOne trace{qo, qa, to, ta, stride, band, go, ge, fs, stop_pen};
        Path scratch;
        std::vector<i64> donors, unique;
        std::vector<Placement> placements;
        std::vector<ColumnVote> count;
        std::vector<double> dose;
        auto visit = [&](i64 s, i64 k, auto&& consume) {
            if (packed && BackwardPaths{starts_data}.visit(k, hits + 10*k, packed, consume)) return;
            i32 tmp[10]{};
            scratch.clear();
            trace((i32)s, pt[k], qp[k], tp[k], tmp, &scratch, bands ? bands[k] : band);
            for (auto p : scratch) consume(p);
        };
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (i64 s = 0; s < ns; ++s) {
            const i64 first = starts[s], stop = starts[s + 1];
            if (first == stop)
                continue;
            std::fill(result + 2 * first, result + 2 * stop, 0.0);
            if (stop == first + 1 ||
                std::none_of(excess + first, excess + stop, [](double w) { return w > 0; }))
                continue;
            const u8* q = qa + qo[s];
            count.clear();
            count.resize((size_t)(qo[s + 1] - qo[s]));
            donors.clear();
            placements.clear();
            unique.resize(stop - first);
            dose.assign(stop - first, 0.0);
            // Equal sequences have equal scores. In a row sorted by
            // (score, canonical order), all copies are consecutive.
            for (i64 k = first; k < stop; ++k) {
                const i64 id = k - first;
                const i64 length = to[pt[k] + 1] - to[pt[k]];
                const i32* dst = hits + 10*k;
                placements.emplace_back(dst[2], length-1-dst[3]);
                unique[id] = k;
                if (id && length == to[pt[k-1]+1] - to[pt[k-1]] &&
                    qp[k] == qp[k-1] && tp[k] == tp[k-1] &&
                    !std::memcmp(ta + to[pt[k]], ta + to[pt[k-1]], (size_t)length)) {
                    unique[id] = unique[id-1];
                    continue;
                }
                // An exact copy supplies no information beyond the query.
                if (excess[k] <= 0 || !dst[6]) continue;
                const double w = dose[id] = -std::expm1(-excess[k]);
                donors.push_back(k);
                const double miss = w == 1. ? 0. : std::log1p(-w);
                visit(s, k, [&](Aligned p) {
                    if (q[p.i] < 20 && p.a < 20) count[p.i].add(p.a, miss, w == 1.);
                });
            }
            if (donors.empty()) continue;
            for (auto& c : count) if (c.observed) c.prepare(lr, lpi);
            for (i64 k = first; k < stop; ++k) {
                const i64 id = k - first;
                double* out = result + 2 * k;
                if (unique[id] != k) {
                    std::copy_n(result + 2 * unique[id], 2, out);
                    std::copy_n(update + 3*unique[id], 3, update + 3*k);
                    continue;
                }
                const double self = dose[id];
                const double length = std::sqrt((double)(to[pt[k] + 1] - to[pt[k]]));
                double a = 1., b = 1., c = 1., support = 0.;
                for (i64 j : donors) {
                    if (j == k) continue;
                    const double d = length - std::sqrt((double)(to[pt[j] + 1] - to[pt[j]]));
                    const double z = dose[j-first] * std::exp(-d * d);
                    a += z;
                    c += z * placements[id].predict(placements[j-first]);
                    b += dose[j-first];
                    // For correlated peers, only assume as much support
                    // as the strongest single independent-of-test target.
                    support = std::max(support, excess[j]);
                }
                update[3*k] = a / b;
                update[3*k + 1] = c / b;
                update[3*k + 2] = support;
                visit(s, k, [&](Aligned p) {
                    const int x = q[p.i], y = p.a;
                    if (x >= 20 || y >= 20)
                        return;
                    auto& c = count[p.i];
                    if (c.observed == (size_t)(self > 0)) return;
                    const double remove = c.contribution(y, self);
                    const int key = !remove ? y : (remove == 1. ? 20 + y : -1);
                    if (key >= 0 && (c.known & (u64(1) << key))) {
                        out[0] += c.saved[0][key];
                        out[1] += c.saved[1][key];
                        return;
                    }
                    double sx = 0, sy = 0, xy = 0, sum = 0;
                    for (int j = 0; j < 20; ++j) {
                        const double z = !remove ? c.post[j]
                            : remove == 1. ? c.post[j] / root[20*y+j]
                            : c.post[j] * std::exp(-remove * lr[20*y+j]);
                        const double u = z * root[20 * x + j], v = root[20 * y + j];
                        sx += u;
                        sy += z * v;
                        xy += u * v;
                        sum += z;
                    }
                    // Posterior odds of one ancestry vs independent donors,
                    // before either tested residue enters. One denominator per
                    // possible unrelated endpoint, relative to the direct pair.
                    const double r = sum / (1 + sum);
                    const double direct = pair[20 * x + y];
                    const double u = std::log1p(r * (xy / (sx * direct) - 1));
                    const double v = std::log1p(r * (xy / (sy * direct) - 1));
                    if (key >= 0) {
                        c.known |= u64(1) << key;
                        c.saved[0][key] = u;
                        c.saved[1][key] = v;
                    }
                    out[0] += u;
                    out[1] += v;
                });
            }
        }
    }
}

#if defined(PARALLAX_X86_RUNTIME_AVX2)
// A stripe only needs the positive parts of E,F: gaps cannot raise a score.
// Represent H in [0,255-bias], where bias offsets the minimum substitution.
// If saturation could change a score, discard this pass and widen.
struct ByteStripe {
    std::vector<u8> state, prof;
    std::vector<i16> wide_prof, wide_h, wide_f;
};
struct ByteMatrix {
    u8 lut[22][32] = {};
    static constexpr int bias = 4;
    ByteMatrix() {
        for (int a = 0; a < 22; ++a)
            for (int b = 0; b < 22; ++b) {
                const int s = (a < 20 && b < 20) ? B62_I8[a][b] : ((a == 20 || b == 20) ? -4 : -1);
                lut[a][b] = (u8)(bias + s);
            }
    }
};
__attribute__((target("avx2"))) static inline __m256i first_byte(__m256i v) {
    return _mm256_alignr_epi8(v, _mm256_permute2x128_si256(v, v, 0x08), 15);
}
__attribute__((target("avx2"))) static inline __m256i bytes_load(const u8* p) {
    return _mm256_loadu_si256((const __m256i*)p);
}
__attribute__((target("avx2"))) static inline void bytes_put(u8* p, __m256i a) {
    _mm256_storeu_si256((__m256i*)p, a);
}
__attribute__((target("avx2"))) static void bytes_plan(ByteStripe& mem, const ByteMatrix& mat, const u8* t,
                                                       int nt, bool rev_t) {
    const size_t blocks = ((size_t)nt + 31) / 32;
    const size_t w = blocks * 32;
    if (mem.prof.size() < 22 * w)
        mem.prof.resize(22 * w);
    for (size_t b = 0; b < blocks; ++b) {
        u8 letter[32];
        for (size_t l = 0; l < 32; ++l) {
            const size_t j = l * blocks + b;
            letter[l] = j < (size_t)nt ? std::min<u8>(t[rev_t ? nt - 1 - j : j], 21) : 21;
        }
        const __m256i v = bytes_load(letter);
        const __m256i high = _mm256_cmpgt_epi8(v, _mm256_set1_epi8(15));
        for (size_t a = 0; a < 22; ++a) {
            __m256i r = bytes_load(mat.lut[a]);
            __m256i lo = _mm256_shuffle_epi8(_mm256_permute2x128_si256(r, r, 0x00), v);
            __m256i hi = _mm256_shuffle_epi8(_mm256_permute2x128_si256(r, r, 0x11), v);
            bytes_put(mem.prof.data() + a * w + 32 * b, _mm256_blendv_epi8(lo, hi, high));
        }
    }
}

template <int S>
__attribute__((target("avx2"))) static int bytes_run(ByteStripe& mem, const u8* q, int nq, const u8* t, int nt,
                                                     bool rev_t, int go, int ge, int fs, int stop) {
    if (nq <= 0 || nt <= 0)
        return 0;
    constexpr int rows = S == 1 ? 2 : 5;
    const size_t w = ((size_t)nt + 31) / 32 * 32;
    const size_t size = (rows + S) * w;
    if (mem.state.size() < size)
        mem.state.resize(size);
    std::memset(mem.state.data(), 0, size);
    const __m256i op = _mm256_set1_epi8((char)go), ex = _mm256_set1_epi8((char)ge);
    const __m256i sl = _mm256_set1_epi8((char)fs), bias = _mm256_set1_epi8(ByteMatrix::bias);
    const bool bounded = stop > 0 && stop <= 255 - ByteMatrix::bias;
    const __m256i limit = _mm256_set1_epi8((char)(bounded ? stop - 1 : 0));
    __m256i best = _mm256_setzero_si256();
    for (int i = 0; i < nq; ++i) {
        u8* cur = mem.state.data() + ((size_t)i % rows) * w;
        u8* gap = mem.state.data() + (rows + (size_t)i % S) * w;
        const u8* old = mem.state.data() + (((size_t)i + rows - S) % rows) * w;
        const u8* left = mem.state.data() + (((size_t)i + 3) % rows) * w;
        const u8* right = mem.state.data() + (((size_t)i + 1) % rows) * w;
        const u8* sub = mem.prof.data() + std::min<int>(q[i], 21) * w;
        __m256i d = bytes_load(old + w - 32);
        if constexpr (S == 3)
            d = _mm256_max_epu8(
                d,
                _mm256_subs_epu8(_mm256_max_epu8(bytes_load(left + w - 32), bytes_load(right + w - 32)), sl));
        d = first_byte(d);
        __m256i e = _mm256_setzero_si256();
        for (size_t j = 0; j < w; j += 32) {
            const __m256i top = bytes_load(old + j);
            const __m256i f =
                _mm256_max_epu8(_mm256_subs_epu8(top, op), _mm256_subs_epu8(bytes_load(gap + j), ex));
            bytes_put(gap + j, f);
            const __m256i x = _mm256_subs_epu8(_mm256_adds_epu8(d, bytes_load(sub + j)), bias);
            __m256i h = _mm256_max_epu8(x, f);
            bytes_put(cur + j, _mm256_max_epu8(h, e));
            best = _mm256_max_epu8(best, h);
            e = _mm256_max_epu8(_mm256_subs_epu8(h, op), _mm256_subs_epu8(e, ex));
            d = top;
            if constexpr (S == 3)
                d = _mm256_max_epu8(
                    top, _mm256_subs_epu8(_mm256_max_epu8(bytes_load(left + j), bytes_load(right + j)), sl));
        }
        // No gap extension can improve `best`. Carry E across physical stripes
        // until it cannot improve H or the next E anywhere in the stripe.
        for (int round = 1; round < 32; ++round) {
            e = first_byte(e);
            size_t j = 0;
            for (; j < w; j += 32) {
                __m256i h = bytes_load(cur + j);
                __m256i more = _mm256_subs_epu8(e, _mm256_subs_epu8(h, op));
                if (_mm256_testz_si256(more, more))
                    break;
                bytes_put(cur + j, _mm256_max_epu8(h, e));
                e = _mm256_subs_epu8(e, ex);
            }
            if (j < w)
                break;
        }
        if (bounded) {
            const __m256i high = _mm256_subs_epu8(best, limit);
            if (!_mm256_testz_si256(high, high))
                return stop;
        }
    }
    u8 a[32];
    bytes_put(a, best);
    const int r = *std::max_element(a, a + 32);
    if (r < 255 - ByteMatrix::bias)
        return r;
    return sw_b62_striped_avx2_one(q, nq, S, t, nt, rev_t, go, ge, fs, -4, stop, mem.wide_prof, mem.wide_h,
                                   mem.wide_f);
}
#endif

// Return both full reverse controls in strand-major order. The early stop
// is shared: saturation of either score can prove the pair cannot pass.
extern "C" void fast_cpu_sw_b62_reflected_stop(i64 n, const i32* pq, const i32* pt, const i32* po,
                                               const i32* pl, const i64* qo, const u8* qa, int step,
                                               const i64* to, const u8* ta, int rt, int go, int ge, int fs,
                                               int stop_pen, int force, const i32* stops, float* scores) {
#if defined(PARALLAX_X86_RUNTIME_AVX2)
    const ByteMatrix mat;
    const bool use = !force && cpu_supports_avx2_runtime() && stop_pen == -4 && ge > 0 && go >= ge &&
                     go <= 255 && fs >= 0 && fs <= 255;
#else
    (void)force;
#endif
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#if defined(PARALLAX_X86_RUNTIME_AVX2)
        ByteStripe mem;
#endif
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (i64 k = 0; k < n; ++k) {
            const int it = pt[k], lt = (int)(to[it + 1] - to[it]), lq = pl[k];
            const u8* t = ta + to[it];
            const int stop = stops ? stops[k] : 0;
#if defined(PARALLAX_X86_RUNTIME_AVX2)
            if (use)
                bytes_plan(mem, mat, t, lt, rt != 0);
#endif
            for (int rev = 0; rev < (step == 3 ? 2 : 1); ++rev) {
                const int s = pq[k] ^ rev;
                const u8* q = qa + (rev ? qo[s + 1] - po[k] - lq : qo[s] + po[k]);
                int best = -1;
#if defined(PARALLAX_X86_RUNTIME_AVX2)
                if (use)
                    best = step == 3 ? bytes_run<3>(mem, q, lq, t, lt, rt != 0, go, ge, fs, stop)
                                     : bytes_run<1>(mem, q, lq, t, lt, rt != 0, go, ge, fs, stop);
#endif
                if (best < 0)
                    best = sw_b62_scalar_one(q, lq, step, t, lt, rt != 0, go, ge, fs, stop_pen, stop);
                scores[k + n * rev] = best * 0.34657359027997264f;
            }
        }
    }
}

// The competing explanations must refer to the same locus. Charge dependence
// only for the amino acids that supplied substitution scores, not for other
// phases or unaligned flanking repeats. Use paired columns from the actual
// bounded traceback, not a second heuristic selection of frame or region.
// Exact C-infinity smooth Karlin-Altschul MGF ratio over the alignment's OWN
// traced aligned residue counts (cq[0..19], ct[0..19]), Dirichlet-regularized
// with derived Shannon effective alphabet size alpha = exp(H(pi0)) (~= 17.9692).
static float solve_aligned_hsp_mgf_ratio(
    const Path& path, const u8* q_seq,
    const double* E, const double* aa_bg, double alpha,
    const double* lam_grid, int G, double lam_ref
) {
    const size_t M = path.size();
    if (M == 0 || G <= 0) return 1.0f;
    // Exact symmetric bidirectional Laplace-EMA score-slope weighting along the
    // engine's own traced alignment (scale = derived Shannon alpha = exp(H(pi0))):
    // zero thresholds, zero pre-screens, exact Q <-> T & forward <-> reverse symmetry!
    const double gamma = std::exp(-1.0 / alpha);
    std::vector<double> dv(M), fwd(M), nf(M);
    double prev_v = 0.0, sf = 0.0, snf = 0.0;
    for (size_t k = 0; k < M; ++k) {
        const double vk = (double)path[M - 1 - k].dv;
        const double d = vk - prev_v;
        prev_v = vk;
        dv[k] = d;
        sf = gamma * sf + d;
        snf = gamma * snf + 1.0;
        fwd[k] = sf;
        nf[k] = snf;
    }
    double cq[20] = {}, ct[20] = {};
    double sw = 0.0, sw2 = 0.0;
    std::vector<double> wv(M, 0.0);
    double sb = 0.0, snb = 0.0;
    for (size_t k = M; k-- > 0;) {
        sb = gamma * sb + dv[k];
        snb = gamma * snb + 1.0;
        const double slope = (fwd[k] + sb - dv[k]) / std::max(1.0, nf[k] + snb - 1.0);
        const double w = (slope > 0.0) ? (slope * slope) : 0.0;
        if (w <= 0.0) continue;
        const auto& stp = path[M - 1 - k];
        const u8 qa = q_seq[stp.i], ta = stp.a;
        if (qa < 20 && ta < 20) {
            wv[k] = w;
            cq[qa] += w; ct[ta] += w;
            sw += w; sw2 += w * w;
        }
    }
    const double den_off = sw * sw - sw2;
    if (sw <= 0.0 || sw2 <= 0.0 || den_off <= 1e-12) return 1.0f;
    // Exact U-statistic off-diagonal Karlin-Altschul MGF (i != j): removes homologous self-coincidence bias!
    const double n_eff = (sw * sw) / sw2;
    const double inv_sw = 1.0 / sw;
    const double denom2 = (n_eff + alpha) * (n_eff + alpha);
    const double c_off = (n_eff * n_eff) / denom2;
    const double c_cr  = (n_eff * alpha) / denom2;
    const double c_bg  = (alpha * alpha) / denom2;
    auto eval_m = [&](int g) -> double {
        const double* eg = E + (size_t)g * 400;
        double m_all = 0.0, m_qbg = 0.0, m_bgt = 0.0, m_bg = 0.0, m_diag = 0.0;
        for (int a = 0; a < 20; ++a) {
            const double* ega = eg + a * 20;
            double s_t = 0.0, s_b = 0.0;
            for (int b = 0; b < 20; ++b) { s_t += ct[b] * ega[b]; s_b += aa_bg[b] * ega[b]; }
            m_all += cq[a] * s_t;
            m_qbg += (cq[a] * inv_sw) * s_b;
            m_bgt += aa_bg[a] * (s_t * inv_sw);
            m_bg  += aa_bg[a] * s_b;
        }
        for (size_t k = 0; k < M; ++k) {
            if (wv[k] <= 0.0) continue;
            const auto& stp = path[M - 1 - k];
            m_diag += (wv[k] * wv[k]) * eg[(int)q_seq[stp.i] * 20 + (int)stp.a];
        }
        const double m_off = std::max(0.0, (m_all - m_diag) / den_off);
        return c_off * m_off + c_cr * (m_qbg + m_bgt) + c_bg * m_bg;
    };
    double lam_star = lam_grid[G - 1];
    if (eval_m(0) >= 1.0) {
        lam_star = lam_grid[0];
    } else if (eval_m(G - 1) >= 1.0) {
        int lo = 0, hi = G - 1;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (eval_m(mid) >= 1.0) hi = mid; else lo = mid;
        }
        const double ml = eval_m(lo), mh = eval_m(hi);
        const double denom = mh - ml;
        const double frac = (denom > 1e-12) ? ((1.0 - ml) / denom) : 0.0;
        lam_star = lam_grid[lo] + frac * (lam_grid[hi] - lam_grid[lo]);
    }
    return (float)std::min(1.0, std::max(0.05, lam_star / lam_ref));
}

extern "C" void fast_cpu_local_alignment_mgf(i64 n, const i32* pq, const i32* pt, const i32* qp, const i32* tp,
                                             const i64* qo, const u8* qa, int stride, const i64* to, const u8* ta,
                                             int band, int go, int ge, int fs, int stop_pen, float* scores,
                                             double* dependence, i32* offset, i32* span, i32* alignments,
                                             i64* starts_data, u8* packed,
                                             const i32* bands,
                                             const double* b62, const double* aa_bg,
                                             const double* lam_grid, int G, double lam_ref,
                                             float* mgf_ratio_out) {
    const bool do_mgf = (mgf_ratio_out != nullptr && b62 != nullptr && aa_bg != nullptr && lam_grid != nullptr && G > 0 && lam_ref > 0.0);
    double alpha = 18.0;
    std::vector<double> E_tab;
    if (do_mgf) {
        double ent = 0.0;
        for (int a = 0; a < 20; ++a) if (aa_bg[a] > 0.0) ent -= aa_bg[a] * std::log(aa_bg[a]);
        alpha = std::exp(ent);
        E_tab.resize((size_t)G * 400);
        for (int g = 0; g < G; ++g) {
            const double lg = lam_grid[g];
            double* eg = E_tab.data() + (size_t)g * 400;
            for (int a = 0; a < 20; ++a)
                for (int b = 0; b < 20; ++b)
                    eg[a * 20 + b] = std::exp(lg * b62[a * 20 + b]);
        }
    }
    // The dependence estimate belongs to a raw interval of the input,
    // not to any one target's alignment. Record the phase counts during
    // traceback; share identical intervals only within this query.
    struct Phases { int used[3]{}; };
    std::vector<Phases> phases(n);
    std::atomic<i64> cursor{0};
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        TraceOne trace{qo, qa, to, ta, stride, band, go, ge, fs, stop_pen};
        Path path;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
        for (i64 k = 0; k < n; ++k) {
            const int s = pq[k];
            i32* dst = alignments + 10 * k;
            std::fill_n(dst, 10, 0);
            path.clear();
            trace(s, pt[k], qp[k], tp[k], dst, &path, bands ? bands[k] : band);
            if (starts_data && packed)
                starts_data[k] = BackwardPaths::save(path, dst[1], packed, starts_data[n], cursor);
            offset[k] = dst[0];
            span[k] = dst[1] - dst[0] + 1;
            scores[k] = dst[9] * 0.34657359027997264f;
            const int step = stride;
            for (auto p : path) ++phases[k].used[(p.i - dst[0]) % step];
            if (do_mgf) mgf_ratio_out[k] = solve_aligned_hsp_mgf_ratio(path, qa + qo[s], E_tab.data(), aa_bg, alpha, lam_grid, G, lam_ref);
        }
    }
    std::vector<i64> starts;
    for (i64 k = 0; k < n; ++k)
        if (!k || pq[k-1] != pq[k]) starts.push_back(k);
    starts.push_back(n);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<u8> aa;
        std::unordered_map<u64, double> cache;
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
        for (i64 h = 0; h < (i64)starts.size() - 1; ++h) {
            cache.clear();
            const u8* q = qa + qo[pq[starts[h]]];
            for (i64 k = starts[h]; k < starts[h + 1]; ++k) {
                const auto* dst = alignments + 10*k;
                int pairs = 0;
                double variance = 0.;
                for (int r = 0; r < stride; ++r) {
                    const int count = phases[k].used[r];
                    if (!count) continue;
                    pairs += count;
                    const i64 lo = (i64)dst[0] + r, width = (dst[1] - lo) / stride + 1;
                    const u64 key = (u64(lo) << 32) | u32(width);
                    auto [it, fresh] = cache.emplace(key, 0.);
                    if (fresh) {
                        aa.clear();
                        for (i64 i = lo; i <= dst[1]; i += stride) aa.push_back(q[i]);
                        it->second = aa_dependence::tau_aa_fn<true>(aa.data(), width, 1, 20);
                    }
                    variance += count * it->second;
                }
                dependence[k] = pairs ? variance / pairs : 1.;
            }
        }
    }
}

extern "C" void fast_cpu_local_alignment(i64 n, const i32* pq, const i32* pt, const i32* qp, const i32* tp,
                                         const i64* qo, const u8* qa, int stride, const i64* to, const u8* ta,
                                         int band, int go, int ge, int fs, int stop_pen, float* scores,
                                         double* dependence, i32* offset, i32* span, i32* alignments,
                                         i64* starts_data, u8* packed,
                                         const i32* bands = nullptr) {
    fast_cpu_local_alignment_mgf(
        n, pq, pt, qp, tp, qo, qa, stride, to, ta, band, go, ge, fs, stop_pen,
        scores, dependence, offset, span, alignments, starts_data, packed, bands,
        nullptr, nullptr, nullptr, 0, 0.0, nullptr);
}

// Both inputs are packed in descending score and canonical target order.
// A candidate can occur in both: retain only the first (the direct
// observation if both scores tie). Empty rows require no special handling.
extern "C" void fast_cpu_merge_anchors(i64 n, int k, const u32* tie, const i32* at, const i16* as,
                                       const i32* aq, const i32* ap, const i32* ac, const i32* bt,
                                       const i16* bs, const i32* bq, const i32* bp, const i32* bc, i32* ot,
                                       i16* os, i32* oq, i32* op, i32* oc, const i32* floor, const i32* panel,
                                       const i32* admin = nullptr, const i32* admax = nullptr,
                                       const i32* bdmin = nullptr, const i32* bdmax = nullptr,
                                       i32* odmin = nullptr, i32* odmax = nullptr,
                                       int q_stride = 1) {
    std::vector<i64> astart((size_t)n + 1), bstart((size_t)n + 1);
    for (i64 i = 0; i < n; ++i) {
        astart[i + 1] = astart[i] + ac[i];
        bstart[i + 1] = bstart[i] + bc[i];
    }
    const bool has_env = (admin && admax && bdmin && bdmax && odmin && odmax);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<i32> seen;
        std::vector<i64> seen_pos;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (i64 i = 0; i < n; ++i) {
            i64 a = astart[i], b = bstart[i];
            const i64 start = a + b;
            const i64 ea = astart[i + 1], eb = bstart[i + 1];
            size_t buckets = 1;
            while (buckets < 2 * (size_t)(ea + eb - start)) buckets *= 2;
            seen.assign(buckets, -1);
            if (has_env) seen_pos.assign(buckets, -1);
            i64 r = start;
            while (a < ea || b < eb) {
                const bool first = b == eb || (a < ea && (as[a] > bs[b] || (as[a] == bs[b] && tie[at[a]] <= tie[bt[b]])));
                const i64 j = first ? a++ : b++;
                const i16 score = first ? as[j] : bs[j];
                const bool over_cap = (r - start >= (panel ? std::max(1, panel[i]) : k) && (!floor || score < floor[i]));
                const i32 t = first ? at[j] : bt[j];
                size_t slot = ((u32)t * 2654435761u) & (buckets - 1);
                while (seen[slot] != -1 && seen[slot] != t) slot = (slot + 1) & (buckets - 1);
                if (seen[slot] == t) {
                    if (has_env) {
                        const i64 prev_r = seen_pos[slot];
                        const i32 fp0 = oq[prev_r] / std::max(1, q_stride), tp0 = op[prev_r];
                        const i32 fp1 = (first ? aq[j] : bq[j]) / std::max(1, q_stride);
                        const i32 tp1 = first ? ap[j] : bp[j];
                        if ((fp1 <= fp0 && tp1 <= tp0) || (fp1 >= fp0 && tp1 >= tp0)) {
                            const i32 d0 = first ? admin[j] : bdmin[j];
                            const i32 d1 = first ? admax[j] : bdmax[j];
                            if (d0 < odmin[prev_r]) odmin[prev_r] = d0;
                            if (d1 > odmax[prev_r]) odmax[prev_r] = d1;
                        }
                    }
                    continue;
                }
                if (over_cap) continue;
                seen[slot] = t;
                if (has_env) seen_pos[slot] = r;
                ot[r] = t;
                os[r] = score;
                oq[r] = first ? aq[j] : bq[j];
                op[r] = first ? ap[j] : bp[j];
                if (has_env) {
                    odmin[r] = first ? admin[j] : bdmin[j];
                    odmax[r] = first ? admax[j] : bdmax[j];
                }
                ++r;
            }
            oc[i] = (i32)(r - start);
        }
    }
    i64 dest = 0;
    for (i64 i = 0; i < n; ++i) {
        const i64 src = astart[i] + bstart[i];
        auto compact = [&](auto* x) {
            if (x && dest != src && oc[i])
                std::memmove(x + dest, x + src, (size_t)oc[i] * sizeof(*x));
        };
        compact(ot);
        compact(os);
        compact(oq);
        compact(op);
        compact(odmin);
        compact(odmax);
        dest += oc[i];
    }
}

// Compact the requested records from one physical block for global scoring.
extern "C" void fast_cpu_gather_targets(i64 n, i64 base, const i32* rows, const i64* src, const u8* aa,
                                        const i64* out, u8* dest) {
    if (n <= 0 || out[n] <= out[0]) return;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (i64 i = 0; i < n; ++i) {
        const i64 t = rows[i] - base;
        const size_t len = (size_t)(src[t + 1] - src[t]);
        if (len) std::memcpy(dest + out[i], aa + src[t], len);
    }
}

// Return a search representative only. Never alter a residue in the input.
extern "C" void fast_cpu_projection_posterior(i64 ns, const i64* starts, const i32* pt, const i32* qp,
                                              const i32* tp, const i64* qo, const u8* qa, int stride,
                                              const i64* to, const u8* ta, int band, int go, int ge, int fs,
                                              int stop_pen, const double* model, const double* weights,
                                              u8* surrogate, double* association,
                                              const i32* bands = nullptr) {
    const double* lr = model + 400;
    const double* lpi = model + 1200;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        TraceOne trace{qo, qa, to, ta, stride, band, go, ge, fs, stop_pen};
        Path path;
        std::vector<PosteriorColumn> count;
        std::unordered_map<std::string_view, bool> seen;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (i64 s = 0; s < ns; ++s) {
            if (starts[s] == starts[s + 1])
                continue;
            const u8* q = qa + qo[s];
            int ql = (int)(qo[s + 1] - qo[s]);
            count.assign((size_t)ql, PosteriorColumn{});
            seen.clear();
            for (i64 k = starts[s]; k < starts[s + 1]; ++k) {
                if (weights[k] <= 0)
                    continue;
                const u8* t = ta + to[pt[k]];
                const int tl = (int)(to[pt[k] + 1] - to[pt[k]]);
                if (!seen.emplace(std::string_view((const char*)t, tl), true).second)
                    continue;
                i32 dst[10]{};
                path.clear();
                trace((int)s, pt[k], qp[k], tp[k], dst, &path, bands ? bands[k] : band);
                if (dst[5] == (int)path.size())
                    continue;
                for (auto p : path) {
                    int a = p.i, b = p.a;
                    if (q[a] >= 20 || b >= 20)
                        continue;
                    auto& c = count[a];
                    ++c.observed;
                    for (int z = 0; z < 20; ++z)
                        c.odds[z] += weights[k] * lr[20 * b + z];
                }
            }
            for (int col = 0; col < ql; ++col) {
                const auto& c = count[col];
                if (!c.observed)
                    continue;
                int x = q[col], which = x;
                double mx = -INFINITY, terms[20];
                for (int z = 0; z < 20; ++z) {
                    terms[z] = lpi[z] + c.odds[z] + lr[20 * x + z];
                    if (terms[z] > mx) {
                        mx = terms[z];
                        which = z;
                    }
                }
                double sum = 0;
                for (double a : terms)
                    sum += std::exp(a - mx);
                surrogate[qo[s] + col] = (u8)which;
                const double ev = mx + std::log(sum);
                association[qo[s] + col] = std::max(0., ev) + std::log1p(std::exp(-std::abs(ev))) - std::log(2.);
            }
        }
    }
}

// The output unit is a subject identifier, not a physical slot. Rank
// in the same order as serialization: (E, -bits, UTF-8 identifier),
// with the canonical sequence order breaking remaining physical ties.
extern "C" i64 fast_cpu_rank_labels(i64 n, const i64* ranges, const i32* ti, const u32* tie,
                                    const i64* start, const char* text, const double* ev,
                                    const double* bits, i64 cap, i64* order) {
    std::vector<i64> count(n);
    auto label = [&](i64 k) {
        const i32 t = ti[k];
        return std::string_view(text + start[t], start[t + 1] - start[t] - 1);
    };
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8)
#endif
    for (i64 r = 0; r < n; ++r) {
        const i64 lo = ranges[r], hi = ranges[r+1];
        auto* row = order + lo;
        std::iota(row, order + hi, lo);
        std::sort(row, order + hi, [&](i64 i, i64 j) {
            if (ev[i] != ev[j]) return ev[i] < ev[j];
            if (bits[i] != bits[j]) return bits[i] > bits[j];
            const int cmp = label(i).compare(label(j));
            return cmp ? cmp < 0 : tie[ti[i]] < tie[ti[j]];
        });
        std::unordered_set<std::string_view> seen;
        for (i64 k = lo; k < hi && count[r] < cap; ++k) {
            const i64 i = order[k];
            if (seen.insert(label(i)).second) row[count[r]++] = i;
        }
    }
    i64 dest = 0;
    for (i64 r = 0; r < n; ++r) {
        std::memmove(order + dest, order + ranges[r], count[r] * sizeof(i64));
        dest += count[r];
    }
    return dest;
}

// Emit every standard column except qseqid. A complete query can then
// be repeated under another name without realigning or reformatting it.
// A nonstandard numeric locale uses the ordinary Python formatter.
extern "C" i64 fast_cpu_format_hits(i64 n, const i32* hits, const double* ev, const double* bits,
                                   const i64* start, const i64* end, const i32* ti,
                                   const i64* offset, const char* names, int width, i64* slots, char* out) {
    char check[8];
    if (std::snprintf(check, sizeof(check), "%.1f", 0.5) != 3 || check[1] != '.' ||
        std::fegetround() != FE_TONEAREST) return -1;
    int bad = 0;
    std::vector<int> bytes(n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:bad)
#endif
    for (i64 k = 0; k < n; ++k) {
        const i32* h = hits + 10 * k;
        const i32 t = ti[k];
        const i64 len = offset[t+1] - offset[t] - 1;
        char* row = out + slots[k];
        std::memcpy(row, names + offset[t], len);
        const double pct = h[4] > 0 ? 100. * h[5] / h[4] : 0.;
        bytes[k] = std::snprintf(row + len, width,
            "\t%.2f\t%d\t%d\t%d\t%lld\t%lld\t%d\t%d\t%.2e\t%.1f\n",
            pct, h[4], h[6], h[7], (long long)start[k], (long long)end[k], h[2] + 1, h[3] + 1, ev[k], bits[k]);
        bad |= bytes[k] < 0 || bytes[k] >= width;
    }
    if (bad) return -1;
    i64 dest = 0;
    for (i64 k = 0; k < n; ++k) {
        const i64 len = slots[k+1] - slots[k] - width + bytes[k];
        std::memmove(out + dest, out + slots[k], len);
        slots[k] = dest;
        dest += len;
    }
    slots[n] = dest;
    return dest;
}

// Start with equal-code runs ordered by identifier. Only ties need the
// full bytes. Never use the recurrence to assert sequence identity.
// Group only byte-identical targets, after sorting by fingerprint.
// Resolve actual hash collisions by sequence and identifier. The scan
// may share extensions for duplicate labels only within one index block.
extern "C" void fast_cpu_copy_groups(i64 size, const u64* code, const uintptr_t* addr,
                                      const i64* lengths, i64* order, i32* copies,
                                      const i64* labels, const char* names,
                                      const i32* base, i32* previous) {
    auto sequence = [&](i64 i) { return std::string_view(reinterpret_cast<const char*>(addr[i]), lengths[i]); };
    auto label = [&](i64 i) { return std::string_view(names + labels[i], labels[i+1] - labels[i] - 1); };
    std::unordered_map<i32, i64> leaders;
    for (i64 a = 0; a < size;) {
        i64 b = a+1;
        while (b < size && code[order[b]] == code[order[a]]) ++b;
        if (b > a+1) {
            const auto first = sequence(order[a]);
            const bool same = std::all_of(order+a+1, order+b, [&](i64 x) {return sequence(x) == first;});
            std::stable_sort(order+a, order+b, [&](i64 x, i64 y) {
                if (!same && sequence(x) != sequence(y)) return sequence(x) < sequence(y);
                return label(x) < label(y);
            });
            while (a < b) {
                i64 end = same ? b : a+1;
                while (end < b && sequence(order[a]) == sequence(order[end])) ++end;
                copies[a] = (i32)(end-a);
                std::fill(copies+a+1, copies+end, 0);
                // Cyclic predecessor in order of increasing canonical rank.
                // Only the least-ranked member has a larger predecessor.
                leaders.clear();
                for (i64 j = a; j < end; ++j) {
                    const i64 row = order[j];
                    const auto [it, fresh] = leaders.emplace(base[row], row);
                    previous[row] = (i32)(row - base[row]);
                    if (!fresh) std::swap(previous[row], previous[it->second]);
                }
                a = end;
            }
        }
        a = b;
    }
}

// Consecutive alignments of one query often share exactly the same
// composition window. Compress these triples without sorting the batch.
// Repeated windows separated by another query may be computed twice;
// this is only storage sharing, not any change to the arithmetic.
extern "C" void fast_cpu_composition_keys(i64 n, const i32* pq, const i32* pt, const i32* po,
                                            const i32* pl, i64* inv_q, i64* inv_t,
                                            i32* iq, i32* off, i32* span, i64* it, i64* counts) {
    size_t cap = 1;
    while (cap < (size_t)n * 2) cap *= 2;
    std::vector<i64> targets(cap, -1);
    i64 nq = 0, nt = 0;
    std::vector<i64> keys;
    for (i64 i = 0; i < n;) {
        i64 end = i + 1;
        while (end < n && pq[end] == pq[i]) ++end;
        size_t slots = 1;
        while (slots < (size_t)(end - i) * 2) slots *= 2;
        keys.assign(slots, -1);
        for (; i < end; ++i) {
            u64 hash = (u64(po[i])*2654435761ULL) ^ (u64(pl[i])*11400714819323198485ULL);
            size_t j = (hash ^ (hash >> 32)) & (slots - 1);
            while (keys[j] >= 0 && (off[keys[j]] != po[i] || span[keys[j]] != pl[i]))
                j = (j + 1) & (slots - 1);
            if (keys[j] < 0) {
                iq[nq] = pq[i]; off[nq] = po[i]; span[nq] = pl[i]; keys[j] = nq++;
            }
            inv_q[i] = keys[j];
            j = (u32(pt[i]) * 2654435761u) & (cap - 1);
            while (targets[j] >= 0 && it[targets[j]] != pt[i]) j = (j + 1) & (cap - 1);
            if (targets[j] < 0) { it[nt] = pt[i]; targets[j] = nt++; }
            inv_t[i] = targets[j];
        }
    }
    counts[0] = nq; counts[1] = nt;
}

// Paired placement exposure.  An excursion consumes the same random span
// X on both molecules. Clip X below at one (an HSP contains a match) and
// count starts including the terminal one. With a=min(m,n), b=max(m,n),
// the product of starts above X=1 is (a+1-X)_+^2 + (b-a)(a+1-X)_+.
// Below X=1, subtract (m+n)(1-X)_+ + (1-X)_+^2 to recover exactly m*n.
static double paired_area(double m, double n, double mu, double variance) {
    if (mu == 0.) return m*n;
    const double var = variance * mu, sd = std::sqrt(var);
    const auto moments = [=](double x) {
        const double d = x - mu, z = d / sd;
        const double p = .5 * std::erfc(-z / std::sqrt(2.));
        const double g = sd * std::exp(-.5 * z * z) / std::sqrt(2. * std::acos(-1.));
        return std::pair<double, double>{d*p+g, (d*d+var)*p+d*g};
    };
    auto [a, b] = std::minmax(m,n);
    const auto [u, v] = moments(a + 1.);
    const auto [l, h] = moments(1.);
    return std::max(std::numeric_limits<double>::min(), (b-a)*u+v-(a+b)*l-h);
}

// One fluctuation law for the calibration fit and for search. Self-consistent
// span at a representative target, then actual lengths in each pair.
extern "C" void fast_cpu_pair_area(i64 chunks, const i64* starts, const double* query,
                                   const double* target, double average, double trials, double k,
                                   double entropy, double variance, double* out) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (i64 c = 0; c < chunks; ++c) {
        const double m = query[starts[c]];
        double lo = 0., hi = std::log(std::max(1., k * trials * average * m)) / entropy;
        while (true) {
            const double mid = (lo + hi) * .5;
            if (mid == lo || mid == hi) break;
            const double count = k * trials * paired_area(m, average, mid, variance);
            if (std::log(count) > mid * entropy) lo = mid;
            else hi = mid;
        }
        for (i64 i = starts[c]; i < starts[c + 1]; ++i)
            out[i] = trials * paired_area(m, target[i], (lo+hi)*.5, variance);
    }
}

// Array-library implementations of these transcendental functions
// vary by SIMD dispatch and release. Evaluate the nominal double functions
// in libm, so batch membership never changes the low bits of a reported hit.
template<class Fn>
static void evaluate_array(i64 n, const double* x, double* out, Fn fn) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (i64 i = 0; i < n; ++i) out[i] = fn(x[i]);
}
extern "C" void fast_cpu_log(i64 n, const double* x, double* out) {
    evaluate_array(n, x, out, [](double v) { return std::log(v); });
}
extern "C" void fast_cpu_exp(i64 n, const double* x, double* out) {
    evaluate_array(n, x, out, [](double v) { return std::exp(v); });
}
extern "C" void fast_cpu_expm1(i64 n, const double* x, double* out) {
    evaluate_array(n, x, out, [](double v) { return std::expm1(v); });
}

// Stable log(exp(a) + exp(b)), with at least one finite term.
static double log_sum_pair(double a, double b) {
    return std::max(a, b) + std::log1p(std::exp(-std::abs(a-b)));
}

// A spurious query can still recruit a related family in the database.
// With probability p, that family predicts target lengths; conditionally
// with probability q, it also predicts the residues at this register.
// Divide L*R by (1-p) + p*L*((1-q) + q*R), not by independent factors
// that would count the same donor twice. Inputs are log(L), log(R), -log(p), -log(q).
static double transfer_evidence(double l, double r, double u, double v) {
    auto log_other = [](double x) {
        return x == 0. ? -std::numeric_limits<double>::infinity() : std::log(-std::expm1(-x));
    };
    const double registered = log_sum_pair(log_other(v) - r, -v);
    return -log_sum_pair(log_other(u) - r - l, registered - u);
}

// Four interval models: unrelated endpoints, one molecule contained in
// the other (both directions), or a complete domain. Endpoint masses come
// from the survival law of a tilted walk. The reference gives all non-empty
// intervals equal probability; the geometry is a working likelihood, not an
// exact null for the maximum over gapped alignments.
extern "C" void fast_cpu_interval_likelihood(
    i64 n, const i32* pq, const i32* qi, const i32* lengths, const i32* aligned,
    const i64* raw, const i64* left, int stride, const double* h, i64 nh,
    const double*, double rate, const double* transfer, const double* profile,
    double* out) {
    const auto end = [=](i64 k) { return k >= 0 && k < nh ? h[k] : 0.; };
    const double slope = std::tanh(rate / 2);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (i64 i = 0; i < n; ++i) {
        const i32* p = aligned + 10*i;
        const double* t = transfer + 3*i;
        const i64 offset = left[pq[i]], length = raw[qi[i]];
        const double m = (double)(length / stride), l = (double)lengths[i];
        const i64 ql = (offset + p[0]) / stride;
        const i64 qr = (length - offset - p[1] - stride) / stride;
        const i64 tl = p[2], tr = lengths[i] - 1 - p[3];
        const double a = (m*(m+1)/2) * end(ql) * end(qr);
        const double b = (l*(l+1)/2) * end(tl) * end(tr);
        // Given one edge, the opposite edge has length minus clip choices.
        // Use the geometric mean over both molecules and both ends under a
        // displacement law with one gap extension per residue of overhang.
        const double drift = (double)(std::abs(ql-tl) + std::abs(qr-tr));
        const double choices = std::sqrt((m-ql)*(m-qr)*(l-tl)*(l-tr));
        const double joint = std::sqrt(choices*a*b) * slope * std::exp((-rate/2) * drift);
        const double d = std::sqrt(m) - std::sqrt(l);
        const double full = joint * std::exp(-d * d);
        const double direct = 1 + b + a + full;
        const double linked = t[0]*(1+b) + a*t[1] + full;
        // Prior odds of residue transfer are the geometric mean of the two
        // fractions actually observed. Count origins on the full molecule,
        // including both strands when a codon of width three is observed.
        const i64 covered = (i64)p[1] - p[0] + stride;
        const i64 origins = length - covered + 1;
        const double observed = (p[3] - p[2] + 1) / l;
        const double odds = std::sqrt((double(covered) / length) * observed);
        const double log_odds = (profile ? profile[i] : 0.) + std::log(odds);
        const double residues = log_sum_pair(0., log_odds) - std::log1p(odds);
        // Under the correlated-database null (target k is a paralog of donor j),
        // k inherits j's query locus (q = 1 -> registration = 0) and t[2] already
        // charges both strands via exposure = K * areas (no extra +log(2)).
        (void)origins;
        const double registration = 0.;
        const double family = t[2];
        out[i] = std::log(direct / 4) + transfer_evidence(
            std::log(linked / direct), residues, family, registration);
    }
}

// =============================================================================
// Exact banded alignment string + opcode emission via TraceOne (100% column-
// projection parity with fast_cpu_local_alignment_mgf on primary HSP #1).
// =============================================================================
extern "C" int32_t fast_cpu_trace_banded_strings_one(
    const u8* q, int32_t Lq, int32_t q_stride,
    const u8* t, int32_t Lt,
    int32_t aqp, int32_t atp, int32_t band,
    int32_t go, int32_t ge, int32_t fs, int32_t stop_pen,
    i32* out_tb10,
    char* out_qaln, char* out_taln, u8* out_ops, int32_t aln_cap
) {
    if (out_tb10) std::fill_n(out_tb10, 10, 0);
    if (!q || !t || Lq <= 0 || Lt <= 0 || (q_stride != 1 && q_stride != 3)) return 0;
    const i64 qo[2] = {0, (i64)Lq};
    const i64 to[2] = {0, (i64)Lt};
    i32 dst[10] = {0};
    std::vector<char> q_rev, t_rev;
    std::vector<u8> op_rev;
    const size_t est = (size_t)std::min(Lq / q_stride + Lt + 16, 4096);
    q_rev.reserve(est);
    t_rev.reserve(est);
    if (out_ops) op_rev.reserve(est);
    TraceOne trace{qo, q, to, t, (int)q_stride, (int)band, (int)go, (int)ge, (int)fs, (int)stop_pen};
    trace(0, 0, (int)aqp, (int)atp, dst, nullptr, (int)band, &q_rev, &t_rev, out_ops ? &op_rev : nullptr);
    if (out_tb10) std::copy_n(dst, 10, out_tb10);
    const int alen = (int)q_rev.size();
    if (out_qaln && out_taln && aln_cap > 0 && alen > 0) {
        const int copy_n = std::min(alen, (int)aln_cap);
        for (int k = 0; k < copy_n; ++k) {
            out_qaln[k] = q_rev[(size_t)(alen - 1 - k)];
            out_taln[k] = t_rev[(size_t)(alen - 1 - k)];
            if (out_ops) out_ops[k] = op_rev[(size_t)(alen - 1 - k)];
        }
    }
    return alen;
}

// Boxes of a window that earlier hits occupy, as the covered columns of a row.
struct MaskCover {
    int n, rows;
    const i32 *q0, *q1, *t0, *t1;
    std::vector<std::pair<int, int>> columns{};  // sorted, disjoint, clipped to [0, width)
    int from = 0, to = 0, width = -1;            // rows [from, to) have these columns

    // True if the columns differ from those of the previous call.
    bool move_to(int i, int cur_lt) {
        if (cur_lt == width && i >= from && i < to) return false;
        columns.clear();
        width = cur_lt;
        from = i;
        to = rows;
        for (int m = 0; m < n; ++m) {
            if (t0[m] > t1[m] || i > q1[m]) continue;
            to = std::min(to, i < q0[m] ? (int)q0[m] : (int)q1[m] + 1);
            const int lo = std::max(0, (int)t0[m]), hi = std::min(cur_lt - 1, (int)t1[m]);
            if (i >= q0[m] && lo <= hi) columns.emplace_back(lo, hi);
        }
        std::sort(columns.begin(), columns.end());
        size_t k = 0;
        for (const auto& c : columns) {
            if (k && c.first <= columns[k - 1].second + 1) columns[k - 1].second = std::max(columns[k - 1].second, c.second);
            else columns[k++] = c;
        }
        columns.resize(k);
        return true;
    }
};

// One row of the masked frameshift aligner over the unmasked columns [a, b), split into loops without a
// carried dependency (compilers vectorize them) and the horizontal-gap recurrence. Rows are padded by one
// zero column on the left. Same maxima and tie order as the cell-by-cell recurrence:
// codon step > 2-nt > 4-nt step; stop at 0 > diagonal > E > F.
struct MaskedRow {
    const i32 *h3, *h2, *h4, *f3;  // H and F of the rows this one extends
    const i32* sub;                // substitution scores of this row's residue
    i32 *h, *f, *e, *top;          // outputs and per-row scratch
    u8* trace;
    i32 go, ge, fs, neg;
};
static inline __attribute__((always_inline)) i32 masked_row_impl(const MaskedRow& r, int a, int b) {
    const i32 *__restrict h3 = r.h3, *__restrict h2 = r.h2, *__restrict h4 = r.h4, *__restrict f3 = r.f3, *__restrict sub = r.sub;
    i32 *__restrict h = r.h, *__restrict f = r.f, *__restrict e = r.e, *__restrict top = r.top;
    const i32 go = r.go, ge = r.ge, fs = r.fs;
    for (i64 j = a; j < b; ++j) {
        const i32 d3 = h3[j - 1], d2 = h2[j - 1] - fs, d4 = h4[j - 1] - fs;
        const i32 m = d2 > d3 ? d2 : d3;
        const i32 d = (d4 > m ? d4 : m) + sub[j];
        const i32 fo = h3[j] - go, fe = f3[j] - ge;
        top[j] = d > 0 ? d : 0;
        f[j] = fe > fo ? fe : fo;
    }
    // e[j] = max over k < j of max(top, f)[k] - go - ge * (j - 1 - k): a running maximum once each
    // column is shifted by ge * j. Opening from a cell that itself ends in E never wins (go >= ge).
    const i32 shift = go - ge;
    for (i64 j = a; j < b; ++j) e[j] = (top[j] > f[j] ? top[j] : f[j]) - shift + ge * (i32)(j - a);
    i32 run = r.neg;
    for (i64 j = a; j < b; ++j) {
        const i32 x = e[j];
        e[j] = run;
        run = x > run ? x : run;
    }
    for (i64 j = a; j < b; ++j) e[j] -= ge * (i32)(j - a);
    i32 best = 0;
    for (i64 j = a; j < b; ++j) {
        const i32 x = top[j] > e[j] ? top[j] : e[j];
        const i32 v = f[j] > x ? f[j] : x;
        h[j] = v;
        best = v > best ? v : best;
    }
    if (r.trace) {
        u8* __restrict out = r.trace;
        for (i64 j = a; j < b; ++j) {
            const i32 d3 = h3[j - 1], d2 = h2[j - 1] - fs, d4 = h4[j - 1] - fs;
            const i32 x = top[j] > e[j] ? top[j] : e[j];
            i32 c = d4 > (d2 > d3 ? d2 : d3) ? 3 : (d2 > d3 ? 2 : 1);
            c = top[j] > 0 ? c : 0;
            c = e[j] > top[j] ? 4 : c;
            c = f[j] > x ? 5 : c;
            const i32 ee = (e[j - 1] - ge > h[j - 1] - go) ? 8 : 0;
            const i32 fe = (f3[j] - ge > h3[j] - go) ? 16 : 0;
            out[j] = (u8)(c | ee | fe);
        }
        out[a] &= (u8)~8u;
    }
    return best;
}
#if defined(PARALLAX_X86_RUNTIME_AVX2)
__attribute__((target("avx2"))) static i32 masked_row_avx2(const MaskedRow& r, int a, int b) { return masked_row_impl(r, a, b); }
#endif
static i32 masked_row_base(const MaskedRow& r, int a, int b) { return masked_row_impl(r, a, b); }

// The same recurrence by score alone in 16-bit lanes, for the one pass that covers the whole window.
// Column indices are 64-bit: Python builds extensions with -fwrapv, under which a 32-bit `j - 1` may
// wrap, and that keeps these loops scalar.
#if defined(__clang__)
#define PARALLAX_DISTINCT_ROWS _Pragma("clang loop vectorize(assume_safety)")
#elif defined(__GNUC__)
#define PARALLAX_DISTINCT_ROWS _Pragma("GCC ivdep")
#else
#define PARALLAX_DISTINCT_ROWS
#endif
struct ScoreRow {
    const i16 *h3, *h2, *h4, *f3, *sub;
    i16 *h, *f, *gap, *next;
    i16 go, ge, fs;
};
static i16 score_row(const ScoreRow& r, i64 a, i64 b) {
    const i16 *__restrict h3 = r.h3, *__restrict h2 = r.h2, *__restrict h4 = r.h4, *__restrict f3 = r.f3, *__restrict sub = r.sub;
    i16 *__restrict h = r.h, *__restrict f = r.f, *__restrict gap = r.gap, *__restrict next = r.next;
    const i16 go = r.go, ge = r.ge, fs = r.fs;
    i16 best = 0;
    PARALLAX_DISTINCT_ROWS
    for (i64 j = a; j < b; ++j) {
        const i16 d3 = h3[j - 1], d2 = (i16)(h2[j - 1] - fs), d4 = (i16)(h4[j - 1] - fs);
        const i16 m = d2 > d3 ? d2 : d3;
        const i16 d = (i16)((d4 > m ? d4 : m) + sub[j]);
        const i16 fo = (i16)(h3[j] - go), fe = (i16)(f3[j] - ge);
        const i16 fv = fe > fo ? fe : fo;
        const i16 v = d > fv ? d : fv;
        const i16 w = v > 0 ? v : (i16)0;
        f[j] = fv;
        h[j] = w;
        gap[j] = (i16)(w - go);
        best = w > best ? w : best;
    }
    // gap[j - 1]: best gap along the target that ends in column j, by doubling the distance to its
    // opening cell. Opened at score s, a gap is above zero for fewer than (s - go) / ge + 1 columns.
    for (i64 d = 1; d < b - a && (d - 1) * ge < best - go; d *= 2) {
        const i16 cost = (i16)(d * ge);
        std::memcpy(next + a, gap + a, (size_t)d * sizeof(i16));
        PARALLAX_DISTINCT_ROWS
        for (i64 j = a + d; j < b; ++j) {
            const i16 near = gap[j], far = (i16)(gap[j - d] - cost);
            next[j] = far > near ? far : near;
        }
        std::swap(gap, next);
    }
    if (best > go) {
        PARALLAX_DISTINCT_ROWS
        for (i64 j = a + 1; j < b; ++j) h[j] = gap[j - 1] > h[j] ? gap[j - 1] : h[j];
    }
    return best;
}

// Scores of residues 0..19, stop (20) and unknown (21) against every target column, one zero column first.
template <class T> static std::vector<T> target_profile(const u8* t, int Lt, int stop_pen) {
    const size_t w = (size_t)Lt + 1;
    std::vector<T> out(22 * w, 0);
    for (int a = 0; a < 22; ++a)
        for (int j = 0; j < Lt; ++j)
            out[(size_t)a * w + 1 + (size_t)j] = (T)((a < 20 && t[j] < 20) ? (int)B62_I8[a][t[j]] : ((a == 20 || t[j] == 20) ? stop_pen : -1));
    return out;
}

static int max_substitution() { return *std::max_element(&B62_I8[0][0], &B62_I8[0][0] + 400); }

// A masked window by score alone: the best score and its first cell in reading order, and the five H and
// five F rows before every ``every``-th row, from which the traceback refills one stretch at a time.
struct WindowScore {
    i32 best = 0;
    int row = 0, column = 0;
    int every = 0, stripes = 0;  // stripes > 0: columns are stored in striped order
    std::vector<i16> rows{};

    void save(const i16* ring, size_t n, int i) { if (every && i % every == 0) rows.insert(rows.end(), ring, ring + n); }
    // H and F rows before row ``k * every``, each with one zero column first. F at or below zero never matters.
    void restore(int k, int Lt, i32* ring) const {
        const size_t w = rows.empty() ? 0 : (size_t)(stripes ? (Lt + stripes - 1) / stripes * stripes : Lt + 1);
        const int seg = stripes ? (int)(w / (size_t)stripes) : 0;
        for (int r = 0; r < 10; ++r) {
            const i16* from = rows.data() + ((size_t)k * 10 + (size_t)r) * w;
            i32* to = ring + (size_t)r * ((size_t)Lt + 1);
            to[0] = 0;
            for (int j = 0; j < Lt; ++j) to[j + 1] = stripes ? from[(size_t)(j % seg) * (size_t)stripes + (size_t)(j / seg)] : from[j + 1];
        }
    }
};

// False if 16 bits cannot hold the scores.
static bool score_window16(const u8* q, int Lq, int step, const u8* t, int Lt, int go, int ge, int fs, int stop_pen,
                           MaskCover& masks, WindowScore& out) {
    constexpr int MAX16 = std::numeric_limits<i16>::max();
    if (ge < 0 || go < ge || fs < 0 || std::max({go, fs, std::abs(stop_pen)}) > MAX16 / 4) return false;
    const size_t w = (size_t)Lt + 1;
    const i16 NEG = (i16)(-MAX16 / 2);
    const int top_gain = max_substitution();
    const std::vector<i16> profile = target_profile<i16>(t, Lt, stop_pen), no_h(w, 0), no_f(w, NEG);
    std::vector<i16> ring(10 * w, 0), scratch(2 * w, 0);
    std::fill(ring.begin() + 5 * w, ring.end(), NEG);
    for (int i = 0; i < Lq; ++i) {
        out.save(ring.data(), ring.size(), i);
        const auto row = [&](size_t base, int back) { return ring.data() + (base + (size_t)((i - back) % 5)) * w + 1; };
        const bool nt = (step == 3);
        const ScoreRow r{
            i >= step ? row(0, step) : no_h.data() + 1, nt && i >= 2 ? row(0, 2) : no_h.data() + 1,
            nt && i >= 4 ? row(0, 4) : no_h.data() + 1, i >= step ? row(5, step) : no_f.data() + 1,
            profile.data() + (size_t)std::min<int>(q[i], 21) * w + 1,
            row(0, 0), row(5, 0), scratch.data() + 1, scratch.data() + w + 1, (i16)go, (i16)ge, (i16)fs,
        };
        masks.move_to(i, Lt);
        i16 top = 0;
        int from = 0;
        for (const auto& [lo, hi] : masks.columns) {
            if (lo > from) top = std::max(top, score_row(r, from, lo));
            std::fill(r.h + lo, r.h + hi + 1, (i16)0);
            std::fill(r.f + lo, r.f + hi + 1, NEG);
            from = hi + 1;
        }
        if (Lt > from) top = std::max(top, score_row(r, from, Lt));
        if (top > out.best) {
            out.best = top;
            out.row = i;
            out.column = (int)(std::find(r.h, r.h + Lt, top) - r.h);
            if (top > MAX16 - top_gain) return false;
        }
    }
    return true;
}

#if defined(PARALLAX_X86_RUNTIME_AVX2)
// The same in striped (Farrar 2007) unsigned lanes of 8 or 16 bits. Scores below zero never matter: a path that reaches zero starts again.
#define PARALLAX_AVX2_OP __attribute__((target("avx2"))) static inline __m256i
struct Lanes8 {
    using T = u8;
    PARALLAX_AVX2_OP all(int v) { return _mm256_set1_epi8((char)v); }
    PARALLAX_AVX2_OP add(__m256i a, __m256i b) { return _mm256_adds_epu8(a, b); }
    PARALLAX_AVX2_OP sub(__m256i a, __m256i b) { return _mm256_subs_epu8(a, b); }
    PARALLAX_AVX2_OP max(__m256i a, __m256i b) { return _mm256_max_epu8(a, b); }
    PARALLAX_AVX2_OP next(__m256i a) { return _mm256_alignr_epi8(a, _mm256_permute2x128_si256(a, a, 0x08), 15); }
};
struct Lanes16 {
    using T = std::uint16_t;
    PARALLAX_AVX2_OP all(int v) { return _mm256_set1_epi16((short)v); }
    PARALLAX_AVX2_OP add(__m256i a, __m256i b) { return _mm256_adds_epu16(a, b); }
    PARALLAX_AVX2_OP sub(__m256i a, __m256i b) { return _mm256_subs_epu16(a, b); }
    PARALLAX_AVX2_OP max(__m256i a, __m256i b) { return _mm256_max_epu16(a, b); }
    PARALLAX_AVX2_OP next(__m256i a) { return _mm256_alignr_epi8(a, _mm256_permute2x128_si256(a, a, 0x08), 14); }
};
template <class T> PARALLAX_AVX2_OP stripe(const T* p, int s) { return _mm256_loadu_si256((const __m256i*)p + s); }
template <class T> __attribute__((target("avx2"))) static inline void put_stripe(T* p, int s, __m256i v) { _mm256_storeu_si256((__m256i*)p + s, v); }
#undef PARALLAX_AVX2_OP

template <class T> struct Stripes { std::vector<T> profile, rows, open; };
template <class V> __attribute__((target("avx2"))) static bool score_window_avx2(
    const u8* q, int Lq, int step, const u8* t, int Lt, int go, int ge, int fs, int stop_pen, MaskCover& masks,
    Stripes<typename V::T>& mem, WindowScore& out
) {
    using T = typename V::T;
    constexpr int LANES = 32 / (int)sizeof(T), LIMIT = sizeof(T) == 1 ? 255 : std::numeric_limits<i16>::max();
    int bias = -std::min(stop_pen, -1);
    for (const auto& b : B62_I8) for (const int8_t s : b) bias = std::max(bias, -(int)s);
    const int top_gain = max_substitution() + bias;
    if (ge < 0 || go < ge || fs < 0 || bias + top_gain >= LIMIT || std::max({go, ge, fs}) > LIMIT) return false;
    const int seg = (Lt + LANES - 1) / LANES;
    const size_t w = (size_t)seg * LANES;
    const auto lane_of = [&](int j) { return (size_t)(j % seg) * LANES + (size_t)(j / seg); };
    mem.profile.assign(22 * w, 0);
    for (int a = 0; a < 22; ++a)
        for (int j = 0; j < Lt; ++j)
            mem.profile[(size_t)a * w + lane_of(j)] = (T)(bias + ((a < 20 && t[j] < 20) ? (int)B62_I8[a][t[j]] : ((a == 20 || t[j] == 20) ? stop_pen : -1)));
    mem.rows.assign(11 * w, 0);  // five H rows, five F rows, one row of zeros
    mem.open.assign(w, std::numeric_limits<T>::max());
    out = WindowScore{0, 0, 0, out.every, LANES};
    const __m256i zero = _mm256_setzero_si256(), v_go = V::all(go), v_ge = V::all(ge), v_fs = V::all(fs), v_bias = V::all(bias);
    const T* none = mem.rows.data() + 10 * w;
    __m256i v_best = zero;  // the best score so far in every lane
    for (int i = 0; i < Lq; ++i) {
        if constexpr (sizeof(T) == 2) out.save((const i16*)mem.rows.data(), 10 * w, i);
        const auto row = [&](int base, int back) { return mem.rows.data() + (size_t)(base + (i - back) % 5) * w; };
        const T *h3 = i >= step ? row(0, step) : none, *f3 = i >= step ? row(5, step) : none;
        const T *h2 = step == 3 && i >= 2 ? row(0, 2) : none, *h4 = step == 3 && i >= 4 ? row(0, 4) : none;
        const T *sub = mem.profile.data() + (size_t)std::min<int>(q[i], 21) * w, *open = mem.open.data();
        T *h = row(0, 0), *f = row(5, 0);
        if (masks.move_to(i, Lt)) {
            std::fill(mem.open.begin(), mem.open.end(), std::numeric_limits<T>::max());
            for (const auto& [lo, hi] : masks.columns) for (int j = lo; j <= hi; ++j) mem.open[lane_of(j)] = 0;
        }
        __m256i p3 = V::next(stripe(h3, seg - 1)), p2 = V::next(stripe(h2, seg - 1)), p4 = V::next(stripe(h4, seg - 1)), e = zero, top = zero;
        for (int s = 0; s < seg; ++s) {
            const __m256i keep = stripe(open, s), up = stripe(h3, s);
            const __m256i from = V::max(p3, V::sub(V::max(p2, p4), v_fs));
            const __m256i d = V::sub(V::add(from, stripe(sub, s)), v_bias);
            const __m256i fv = _mm256_and_si256(keep, V::max(V::sub(up, v_go), V::sub(stripe(f3, s), v_ge)));
            const __m256i v = _mm256_and_si256(keep, V::max(d, V::max(e, fv)));
            put_stripe(f, s, fv);
            put_stripe(h, s, v);
            top = V::max(top, v);
            e = _mm256_and_si256(keep, V::max(V::sub(v, v_go), V::sub(e, v_ge)));
            p3 = up;
            p2 = stripe(h2, s);
            p4 = stripe(h4, s);
        }
        // Gaps that cross from one stripe into the next, until no lane gains anything.
        for (int lap = 0; lap < LANES; ++lap) {
            e = V::next(e);
            int s = 0;
            for (; s < seg; ++s) {
                const __m256i v = stripe(h, s), gain = V::sub(e, V::sub(v, v_go));
                if (_mm256_testz_si256(gain, gain)) break;
                e = _mm256_and_si256(e, stripe(open, s));
                put_stripe(h, s, V::max(v, e));
                e = V::sub(e, v_ge);
            }
            if (s < seg) break;
        }
        const __m256i gain = V::sub(top, v_best);
        if (_mm256_testz_si256(gain, gain)) continue;
        alignas(32) T lanes[LANES];
        _mm256_store_si256((__m256i*)lanes, top);
        out.best = *std::max_element(lanes, lanes + LANES);
        if (out.best >= LIMIT - top_gain) return false;
        v_best = V::all(out.best);
        out.row = i;
        out.column = 0;
        while (h[lane_of(out.column)] != (T)out.best) ++out.column;
    }
    return true;
}
#endif

// =============================================================================
// Griewank-checkpointed Waterman-Eggert box-masked Gotoh (+ frameshift) HSP
// extractor with exact alignment strings, step opcodes, and exact U-stat MGF.
// Uses bounded O(sqrt(Lq)*Lt) checkpoint memory (never allocates Lq*Lt bytes).
// =============================================================================
extern "C" int32_t fast_cpu_sw_b62_masked_hsp_one(
    const u8* q, int32_t Lq, int32_t q_stride,
    const u8* t, int32_t Lt,
    int32_t go, int32_t ge, int32_t fs, int32_t stop_pen,
    int32_t n_masks,
    const i32* mask_q0, const i32* mask_q1,
    const i32* mask_t0, const i32* mask_t1,
    i32* out_tb10,
    char* out_qaln, char* out_taln, u8* out_ops, int32_t aln_cap,
    const double* b62_d, const double* aa_bg,
    const double* lam_grid, int32_t G, double lam_ref,
    float* out_mgf,
    double* out_tau
) {
    if (out_tb10) std::fill_n(out_tb10, 10, 0);
    if (out_mgf) *out_mgf = 1.0f;
    if (out_tau) *out_tau = 1.0;
    if (!q || !t || Lq <= 0 || Lt <= 0 || (q_stride != 1 && q_stride != 3)) return 0;
    static constexpr char AA_LUT[22] = {
        'A','C','D','E','F','G','H','I','K','L','M','N','P','Q','R','S','T','V','W','Y','*','X'
    };
    const int step = (int)q_stride;
    const i32 NEG = -100000000;
    // Column 0 of every row is a permanent zero, so a row reads its left neighbour without a branch.
    const size_t stride = (size_t)Lt;
    const size_t row_words = stride + 1;
    const size_t ring_words = 10 * row_words;
    const bool use_mask = (n_masks > 0 && mask_q0 && mask_q1 && mask_t0 && mask_t1);

    constexpr int TB_STRIP = 128;
    constexpr int TB_SUPER = 512;
    const bool single = ((size_t)Lq * stride <= (size_t(4) << 20));
    const int strip_rows = single ? (int)Lq : TB_STRIP;

    std::vector<i32> ring(ring_words, 0);
    std::fill(ring.begin() + 5 * row_words, ring.end(), NEG);

    std::vector<u8> bt_strip((size_t)strip_rows * stride, 0);
    std::vector<i32> outer_ckpt, inner_ckpt;
    WindowScore whole;
    const size_t n_outer = single ? 0 : (size_t)(((int)Lq + TB_SUPER - 1) / TB_SUPER);

    const std::vector<i32> profile = target_profile<i32>(t, (int)Lt, stop_pen);
    // Rows before the first one: nothing to extend, and a gap cannot beat a fresh start.
    const std::vector<i32> no_h(row_words, 0), no_f(row_words, NEG);
    std::vector<i32> e_row(row_words, NEG), top_row(row_words, 0);
#if defined(PARALLAX_X86_RUNTIME_AVX2)
    const auto fill_row = cpu_supports_avx2_runtime() ? masked_row_avx2 : masked_row_base;
#else
    const auto fill_row = masked_row_base;
#endif

    MaskCover masks{use_mask ? (int)n_masks : 0, (int)Lq, mask_q0, mask_q1, mask_t0, mask_t1};

    auto run_range = [&](int i_begin, int i_end, int cur_lt, u8* bt_out,
                         int ck_stride, i32* ck_buf,
                         i32* best_io, int* bi_io, int* bj_io) {
        i32* const H = ring.data();
        i32* const F = ring.data() + 5 * row_words;
        i32 best = best_io ? *best_io : 0;
        int bi = bi_io ? *bi_io : 0;
        int bj = bj_io ? *bj_io : 0;

        for (int i = i_begin; i < i_end; ++i) {
            if (ck_stride > 0 && ck_buf != nullptr && ((i - i_begin) % ck_stride) == 0) {
                const size_t slot = (size_t)((i - i_begin) / ck_stride);
                std::memcpy(ck_buf + slot * ring_words, ring.data(), ring_words * sizeof(i32));
            }
            masks.move_to(i, cur_lt);
            const auto row = [&](i32* base, int back) { return base + (size_t)((i - back) % 5) * row_words + 1; };
            const bool nt = (step == 3);
            MaskedRow r{
                i >= step ? row(H, step) : no_h.data() + 1,
                nt && i >= 2 ? row(H, 2) : no_h.data() + 1,
                nt && i >= 4 ? row(H, 4) : no_h.data() + 1,
                i >= step ? row(F, step) : no_f.data() + 1,
                profile.data() + (size_t)std::min<int>(q[i], 21) * row_words + 1,
                row(H, 0), row(F, 0), e_row.data() + 1, top_row.data() + 1,
                bt_out ? bt_out + (size_t)(i - i_begin) * stride : nullptr,
                go, ge, fs, NEG,
            };
            // Fill the open columns between the masked intervals; masked cells restart at zero.
            i32 top = 0;
            int from = 0;
            for (const auto& [lo, hi] : masks.columns) {
                if (lo > from) top = std::max(top, fill_row(r, from, lo));
                std::fill(r.h + lo, r.h + hi + 1, 0);
                std::fill(r.f + lo, r.f + hi + 1, NEG);
                if (r.trace) std::fill(r.trace + lo, r.trace + hi + 1, (u8)0);
                from = hi + 1;
            }
            if (cur_lt > from) top = std::max(top, fill_row(r, from, cur_lt));
            if (best_io && top > best) {
                best = top;
                bi = i;
                bj = (int)(std::find(r.h, r.h + cur_lt, top) - r.h);
            }
        }
        if (best_io) { *best_io = best; *bi_io = bi; *bj_io = bj; }
    };

    i32 best = 0; int bi = 0, bj = 0;
    if (single) {
        run_range(0, (int)Lq, (int)Lt, bt_strip.data(), 0, nullptr, &best, &bi, &bj);
    } else {
        whole.every = TB_SUPER;
        whole.rows.reserve(n_outer * ring_words);
        bool done = false;
#if defined(PARALLAX_X86_RUNTIME_AVX2)
        if (cpu_supports_avx2_runtime()) {
            Stripes<std::uint16_t> mem;
            done = score_window_avx2<Lanes16>(q, (int)Lq, step, t, (int)Lt, go, ge, fs, stop_pen, masks, mem, whole);
        } else
#endif
        done = score_window16(q, (int)Lq, step, t, (int)Lt, go, ge, fs, stop_pen, masks, whole);
        if (done) {
            best = whole.best; bi = whole.row; bj = whole.column;
        } else {
            outer_ckpt.resize(n_outer * ring_words);
            run_range(0, (int)Lq, (int)Lt, nullptr, TB_SUPER, outer_ckpt.data(), &best, &bi, &bj);
        }
    }
    if (best <= 0) return 0;

    int loaded_super = single ? 0 : -1;
    int loaded_strip = single ? 0 : -1;
    int strip_i0 = 0;

    int ci = bi, cj = bj, q_start = bi, t_start = bj;
    int alen = 0, n_id = 0, n_mis = 0, n_go = 0, n_fs = 0, mode = 0;
    const bool want_str = (out_qaln != nullptr && out_taln != nullptr && aln_cap > 0);
    const bool want_mgf = (out_mgf != nullptr && b62_d != nullptr && aa_bg != nullptr && lam_grid != nullptr && G > 0 && lam_ref > 0.0);
    const bool want_path = (want_mgf || out_tau != nullptr);
    std::vector<char> q_rev, t_rev;
    std::vector<u8> op_rev;
    Path path;
    if (want_str) { q_rev.reserve(256); t_rev.reserve(256); if (out_ops) op_rev.reserve(256); }
    if (want_path) path.reserve(256);

    i32 v_cur = best;
    while (ci >= 0 && cj >= 0) {
        if (!single) {
            const int sup = ci / TB_SUPER;
            const int stp = (ci - sup * TB_SUPER) / TB_STRIP;
            if (sup != loaded_super) {
                const int sup_i0 = sup * TB_SUPER;
                const int sup_i1 = std::min(bi + 1, sup_i0 + TB_SUPER);
                const size_t n_in = (size_t)((sup_i1 - sup_i0 + TB_STRIP - 1) / TB_STRIP);
                if (inner_ckpt.size() < n_in * ring_words) inner_ckpt.resize(n_in * ring_words);
                if (outer_ckpt.empty()) whole.restore(sup, (int)Lt, ring.data());
                else std::copy_n(outer_ckpt.begin() + (size_t)sup * ring_words, ring_words, ring.begin());
                run_range(sup_i0, sup_i1, cj + 1, nullptr, TB_STRIP, inner_ckpt.data(), nullptr, nullptr, nullptr);
                loaded_super = sup;
                loaded_strip = -1;
            }
            if (stp != loaded_strip) {
                strip_i0 = sup * TB_SUPER + stp * TB_STRIP;
                const int strip_i1 = std::min(bi + 1, strip_i0 + TB_STRIP);
                std::memcpy(ring.data(), inner_ckpt.data() + (size_t)stp * ring_words, ring_words * sizeof(i32));
                run_range(strip_i0, strip_i1, cj + 1, bt_strip.data(), 0, nullptr, nullptr, nullptr, nullptr);
                loaded_strip = stp;
            }
        }
        const u8 code = bt_strip[(size_t)(ci - strip_i0) * stride + (size_t)cj];
        if (mode == 0) {
            const u8 hc = code & 7u;
            if (hc == 0) break;
            if (hc <= 3) {
                q_start = ci; t_start = cj; alen++;
                const u8 qa_c = q[ci], ta_c = t[cj];
                if (want_str) {
                    q_rev.push_back(AA_LUT[qa_c < 22 ? qa_c : 21]);
                    t_rev.push_back(AA_LUT[ta_c < 22 ? ta_c : 21]);
                    if (out_ops) op_rev.push_back(hc);
                }
                if (want_path) path.push_back({ci, ta_c, (float)v_cur});
                const int sub_c = (qa_c < 20 && ta_c < 20) ? (int)B62_I8[qa_c][ta_c] : ((qa_c == 20 || ta_c == 20) ? stop_pen : -1);
                v_cur -= sub_c - ((hc >= 2) ? fs : 0);
                if (qa_c < 20 && ta_c < 20 && qa_c == ta_c) n_id++;
                else n_mis++;
                if (hc == 2) { n_fs++; ci -= 2; }
                else if (hc == 3) { n_fs++; ci -= 4; }
                else { ci -= step; }
                cj -= 1;
            } else if (hc == 4) { n_go++; mode = 1; }
            else { n_go++; mode = 2; }
        } else if (mode == 1) {
            q_start = ci; t_start = cj; alen++;
            if (want_str) {
                const u8 ta_c = t[cj];
                q_rev.push_back('-');
                t_rev.push_back(AA_LUT[ta_c < 22 ? ta_c : 21]);
                if (out_ops) op_rev.push_back(4u);
            }
            const bool ext = ((code >> 3) & 1u) != 0;
            v_cur += ext ? ge : go;
            cj -= 1;
            if (!ext) mode = 0;
        } else {
            q_start = ci; t_start = cj; alen++;
            if (want_str) {
                const u8 qa_c = q[ci];
                q_rev.push_back(AA_LUT[qa_c < 22 ? qa_c : 21]);
                t_rev.push_back('-');
                if (out_ops) op_rev.push_back(5u);
            }
            const bool ext = ((code >> 4) & 1u) != 0;
            v_cur += ext ? ge : go;
            ci -= step;
            if (!ext) mode = 0;
        }
    }

    if (out_tau && !path.empty()) {
        int used[3] = {0, 0, 0};
        for (const auto& p : path) ++used[(p.i - q_start) % step];
        int pairs = 0;
        double variance = 0.0;
        std::vector<u8> aa_tmp;
        for (int r = 0; r < step; ++r) {
            if (!used[r]) continue;
            pairs += used[r];
            const int lo = q_start + r;
            const int width = (bi - lo) / step + 1;
            aa_tmp.clear();
            aa_tmp.reserve((size_t)std::max(0, width));
            for (int ii = lo; ii <= bi; ii += step) aa_tmp.push_back(q[ii]);
            variance += (double)used[r] * aa_dependence::tau_aa_fn<true>(aa_tmp.data(), (i64)aa_tmp.size(), 1, 20);
        }
        *out_tau = pairs ? (variance / (double)pairs) : 1.0;
    }
    if (want_mgf && !path.empty()) {
        double ent = 0.0;
        for (int a = 0; a < 20; ++a) if (aa_bg[a] > 0.0) ent -= aa_bg[a] * std::log(aa_bg[a]);
        const double alpha = std::exp(ent);
        std::vector<double> E_tab((size_t)G * 400);
        for (int g = 0; g < G; ++g) {
            const double lg = lam_grid[g];
            double* eg = E_tab.data() + (size_t)g * 400;
            for (int a = 0; a < 400; ++a) eg[a] = std::exp(lg * b62_d[a]);
        }
        *out_mgf = solve_aligned_hsp_mgf_ratio(path, q, E_tab.data(), aa_bg, alpha, lam_grid, (int)G, lam_ref);
    }

    if (out_tb10) {
        out_tb10[0] = q_start; out_tb10[1] = bi;
        out_tb10[2] = t_start; out_tb10[3] = bj;
        out_tb10[4] = alen;    out_tb10[5] = n_id;
        out_tb10[6] = n_mis;   out_tb10[7] = n_go;
        out_tb10[8] = n_fs;    out_tb10[9] = best;
    }
    if (want_str && alen > 0) {
        const int copy_n = std::min((int)q_rev.size(), (int)aln_cap);
        for (int k = 0; k < copy_n; ++k) {
            out_qaln[k] = q_rev[(size_t)(q_rev.size() - 1 - k)];
            out_taln[k] = t_rev[(size_t)(t_rev.size() - 1 - k)];
            if (out_ops) out_ops[k] = op_rev[(size_t)(op_rev.size() - 1 - k)];
        }
    }
    return alen;
}

// Exact best score of each window outside its boxes ``masks[mask_offsets[k] .. mask_offsets[k + 1])``,
// each ``(q_lo, q_hi, t_lo, t_hi)``, inclusive, in window coordinates.
extern "C" void fast_cpu_sw_b62_masked_batch(
    i64 P, const i32* pair_q, const i32* pair_t,
    const i64* q_offsets, const u8* q_aa_flat, int q_stride,
    const i64* t_offsets, const u8* t_aa_flat,
    int go, int ge, int fs, int stop_pen,
    const i64* mask_offsets, const i32* masks, i32* out_scores
) {
    if (P <= 0) return;
    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    {
#if defined(PARALLAX_X86_RUNTIME_AVX2)
        const bool wide = cpu_supports_avx2_runtime();
        Stripes<u8> mem8;
        Stripes<std::uint16_t> mem16;
#endif
        std::vector<i32> box;
        #ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
        #endif
        for (i64 k = 0; k < P; ++k) {
            const u8 *q = q_aa_flat + q_offsets[pair_q[k]], *t = t_aa_flat + t_offsets[pair_t[k]];
            const int Lq = (int)(q_offsets[pair_q[k] + 1] - q_offsets[pair_q[k]]), Lt = (int)(t_offsets[pair_t[k] + 1] - t_offsets[pair_t[k]]);
            out_scores[k] = 0;
            if (Lq <= 0 || Lt <= 0) continue;
            const int n = (int)(mask_offsets[k + 1] - mask_offsets[k]);
            box.resize((size_t)n * 4);
            for (int m = 0; m < n; ++m) for (int c = 0; c < 4; ++c) box[(size_t)(c * n + m)] = masks[(mask_offsets[k] + m) * 4 + c];
            const auto cover = [&] { return MaskCover{n, Lq, box.data(), box.data() + n, box.data() + 2 * n, box.data() + 3 * n}; };
            WindowScore found;
            bool done = false;
#if defined(PARALLAX_X86_RUNTIME_AVX2)
            if (wide) { auto m = cover(); done = score_window_avx2<Lanes8>(q, Lq, q_stride, t, Lt, go, ge, fs, stop_pen, m, mem8, found); }
            if (wide && !done) { auto m = cover(); done = score_window_avx2<Lanes16>(q, Lq, q_stride, t, Lt, go, ge, fs, stop_pen, m, mem16, found); }
#endif
            if (!done) { auto m = cover(); found = {}; done = score_window16(q, Lq, q_stride, t, Lt, go, ge, fs, stop_pen, m, found); }
            if (!done) {
                i32 tb[10];
                fast_cpu_sw_b62_masked_hsp_one(q, Lq, q_stride, t, Lt, go, ge, fs, stop_pen, n, box.data(), box.data() + n, box.data() + 2 * n, box.data() + 3 * n,
                                               tb, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0.0, nullptr, nullptr);
                found.best = tb[9];
            }
            out_scores[k] = found.best;
        }
    }
}

// Translate consecutive windows of nucleotides, each on its own: window w holds out_off[w+1]-out_off[w]+2
// nucleotides and yields one residue for every codon that starts in it.
extern "C" void fast_cpu_translate_windows(i64 n, const i64* out_off, const u8* dna, const u8* base, const u8* codon,
                                           u8* out) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (i64 w = 0; w < n; ++w) {
        const u8* s = dna + out_off[w] + 2 * w;
        u8* o = out + out_off[w];
        const i64 m = out_off[w + 1] - out_off[w];
        for (i64 i = 0; i < m; ++i) {
            const u8 a = base[s[i]], b = base[s[i + 1]], c = base[s[i + 2]];
            o[i] = (a < 4 && b < 4 && c < 4) ? codon[(a << 4) | (b << 2) | c] : (u8)21;
        }
    }
}
