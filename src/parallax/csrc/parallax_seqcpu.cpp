// PARALLAX Sequence-Only Fast CPU Native Engine (ABI v11)
// - Portable across Linux x86_64 (runtime CPUID AVX2 dispatch, zero global -mavx2!),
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
#endif

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i16 = int16_t;
using i32 = int32_t;
using i64 = int64_t;

#include "aa_dependence.hpp"

struct Aligned { int i; u8 a; };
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

extern "C" int32_t parallax_seqcpu_abi_version() { return 11; }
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
    static constexpr int N_BINS = 64;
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
        std::vector<std::pair<u32, Cand>> bins[N_BINS];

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
    }

    constexpr i64 T_CHUNK = 32768;
    static constexpr int PB = 64;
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
    std::vector<i16> h, f;
    std::vector<u8> symbols;
};

struct BandRows {
    int8_t table[22][32]{};
    explicit BandRows(int stop) {
        for (int a = 0; a < 22; ++a) {
            for (int b = 0; b < 22; ++b) {
                table[a][b] = (a < 20 && b < 20) ? B62_I8[a][b]
                            : (a == 20 || b == 20) ? (int8_t)stop : (int8_t)-1;
            }
        }
    }
};

static inline i64 band_center(int i, int aq, int at, int step) {
    const i64 r = (i64)i - aq;
    return at + (r < 0 ? (r - step + 1) / step : r / step);
}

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

static bool band_path_block(const u8* q, const u8* t, int lt, const BandRows& scores,
                            int step, int aq, int at, int band, int go, int ge, int fs,
                            const i16* h, size_t pitch, int lo, int start, int high,
                            BandWalk& walk, i32* dst, Path* matched) {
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
        dst[1] = i; dst[3] = j; dst[9] = high;
    }
    auto get = [&](int r, int c) -> int {
        if (r < lo || c < 0 || c >= lt) return 0;
        const i64 center = band_center(r, aq, at, step);
        const int left = band_left(center, band);
        if (c < left || c >= band_right(center, band, lt)) return 0;
        return h[(size_t)(r - origin) * pitch + (c - left)];
    };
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
            if (matched) matched->push_back({i, t[j]});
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

// Balance the active B rows with at most N/B restart states of K rows.
static inline int band_block_length(int n, int k) {
    return std::min(n, (int)std::ceil(std::sqrt((double)n * k)));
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
    const size_t cache_words = (size_t(1) << 20) / sizeof(i16);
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
    const bool vectorized = band_avx2_enabled(q_stride, half_band, go, ge, fs, stop_pen);
    const BandRows scores{vectorized ? stop_pen : 0};
    BandScratch mem{};
    #endif
    std::vector<u8> tr{};
    std::vector<i32> H_ring{}, F_ring{};

    void operator()(i32 qi, i32 ti, int aqp, int atp, i32* dst, Path* matched = nullptr) {
        const int step = q_stride;
        const int NEG = -1000000;
        const int BW = 2 * half_band + 1;
        const u8* q = q_aa_flat + q_offsets[qi];
        int Lq = (int)(q_offsets[qi + 1] - q_offsets[qi]);
        const u8* t = t_aa_flat + t_offsets[ti];
        int Lt = (int)(t_offsets[ti + 1] - t_offsets[ti]);
#if defined(PARALLAX_X86_RUNTIME_AVX2)
        if (vectorized) {
            const int v = q_stride == 3
                ? sw_band_prefix<true, 3>(q, Lq, t, Lt, scores, aqp, atp, half_band, go, ge, fs, mem, dst, matched)
                : sw_band_prefix<true, 1>(q, Lq, t, Lt, scores, aqp, atp, half_band, go, ge, fs, mem, dst, matched);
            if (v < INT16_MAX) return;
            if (matched) matched->clear();
        }
#endif
        if (Lq <= 0 || Lt <= 0) { for (int z = 0; z < 10; ++z) dst[z] = 0; return; }
        int i_lo = std::max(0, aqp - (atp + half_band) * step - step);
        int i_hi = std::min(Lq - 1, aqp + (Lt - 1 - atp + half_band) * step + step);
        int n_rows = i_hi - i_lo + 1;
        if (n_rows <= 0) { for (int z = 0; z < 10; ++z) dst[z] = 0; return; }

        size_t need_tr = (size_t)n_rows * (size_t)BW;
        if (tr.size() < need_tr) tr.resize(need_tr, 0);
        std::memset(tr.data(), 0, need_tr);

        i32 best = 0; int bi = i_lo, bj = 0;
        {
            size_t need_rf = (size_t)5 * (size_t)Lt;
            if (H_ring.size() < need_rf) { H_ring.resize(need_rf, 0); F_ring.resize(need_rf, NEG); }
            std::fill(H_ring.begin(), H_ring.begin() + need_rf, 0);
            std::fill(F_ring.begin(), F_ring.begin() + need_rf, NEG);
            int prev_jlo[5] = {0,0,0,0,0}, prev_jhi[5] = {-1,-1,-1,-1,-1};

            for (int i = i_lo; i <= i_hi; ++i) {
                int diff = i - aqp;
                int jc = atp + ((diff >= 0) ? (diff / step) : ((diff - step + 1) / step));
                int j0_band = jc - half_band;
                int jlo = std::max(0, j0_band);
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
                u8* trow = tr.data() + (size_t)(i - i_lo) * (size_t)BW;

                i32 E = NEG; u8 e_ext = 0;
                i32 prev_h_step = (has_step && jlo > 0) ? Hm_step[jlo - 1] : 0;
                i32 prev_h2 = (has_m2 && jlo > 0) ? Hm2[jlo - 1] : 0;
                i32 prev_h4 = (has_m4 && jlo > 0) ? Hm4[jlo - 1] : 0;

                for (int j = jlo; j <= jhi; ++j) {
                    u8 ta = t[j];
                    int sub = (brow && ta < 20) ? (int)brow[ta] : ((q_stop || ta == 20) ? stop_pen : -1);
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
                    trow[j - j0_band] = (u8)(h_code | (e_ext << 3) | (f_ext << 4));
                    if (h > best) { best = h; bi = i; bj = j; }
                    i32 eo = h - go, ee = E - ge;
                    if (ee > eo) { E = ee; e_ext = 1; } else { E = eo; e_ext = 0; }
                    prev_h_step = Hm_step ? Hm_step[j] : 0;
                    prev_h2 = Hm2 ? Hm2[j] : 0;
                    prev_h4 = Hm4 ? Hm4[j] : 0;
                }
            }
        }
        if (best <= 0) { for (int z = 0; z < 10; ++z) dst[z] = 0; return; }
        int ci = bi, cj = bj;
        int q_start = ci, t_start = cj;
        int alen = 0, n_id = 0, n_mis = 0, n_go = 0, n_fs = 0;
        int mode = 0;
        while (ci >= i_lo && cj >= 0) {
            int diff = ci - aqp;
            int jc = atp + ((diff >= 0) ? (diff / step) : ((diff - step + 1) / step));
            int col = cj - (jc - half_band);
            if (col < 0 || col >= BW) break;
            u8 code = tr[(size_t)(ci - i_lo) * (size_t)BW + (size_t)col];
            if (mode == 0) {
                u8 hc = code & 7u;
                if (hc == 0) break;
                if (hc <= 3) {
                    q_start = ci; t_start = cj; alen++;
                    u8 qa_c = q[ci], ta_c = t[cj];
                    if (matched) matched->push_back({ci, ta_c});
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
                bool ext = ((code >> 3) & 1u) != 0;
                cj -= 1;
                if (!ext) mode = 0;
            } else {
                q_start = ci; t_start = cj; alen++;
                bool ext = ((code >> 4) & 1u) != 0;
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
            out[k] = (float)(lam0 * std::max(0.05, lam_star / lam_ref));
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
                                            i32* panel, const i32* previous) {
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
    }
    std::vector<double> prior(tot_f_aa, 0.);
    std::vector<i32> orf_span((first_shape < 0 && n_fr == 3) ? (size_t)tot_f_aa : 0u, 0);
    const bool track_orf_span = !orf_span.empty();
    if (n_fr == 3) {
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
            const double ls = std::log(survival);
            auto step_log_orf = [&](double v) -> double {
                if (!std::isfinite(v))
                    return ls;
                return ls + (v > 0.0 ? (v + std::log1p(std::exp(-v))) : std::log1p(std::exp(v)));
            };
            for (int s = 0; s < 2; ++s)
                for (int ph = 0; ph < 3; ++ph) {
                    auto d = f_off[(qi + s) * 3 + ph];
                    int m = (int)(f_off[(qi + s) * 3 + ph + 1] - d);
                    double l = -INFINITY, r = -INFINITY;
                    int l_run = 0, r_run = 0;
                    for (int k = 0; k < m; ++k) {
                        if (f_aa[d + k] < 20) {
                            l = step_log_orf(l);
                            ++l_run;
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
                            r = step_log_orf(r);
                            ++r_run;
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

    constexpr int N_BINS = 64;
    struct Info {
        u32 fi, pos;
    };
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
    struct ThrWork {
        std::vector<SpanHit> covers;
        std::vector<i32> seen_t, best_qp, best_tp;
        std::vector<i16> best_s;
        std::vector<u32> touched;
        std::vector<Probe> rows;
        std::vector<std::pair<u32, Cand>> bins[N_BINS];
    };
    std::vector<ThrWork> twork(n_threads);
    for (auto& s : twork) {
        s.covers.resize(Nf);
        s.seen_t.assign(Nq, -1);
        s.best_s.resize(Nq);
        s.best_qp.resize(Nq);
        s.best_tp.resize(Nq);
    }
    std::vector<u64> qwords(tot_f_aa);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (i64 r = 0; r < Nf; r++) {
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
    // Target length opportunities are global; partitioning the same
    // index must not affect any projection, even at an exact threshold.
    const double* rem = target_starts;
    // All requested projections address the same target. Pack their posting
    // lists once and traverse every target only once. The score/tie maximum
    // over a target commutes with this change in enumeration order.
    constexpr int line_count = sizeof(lines) / sizeof(lines[0]);
    const int begin = std::clamp(std::abs(first_shape), 0, line_count);
    const bool require_expected = (first_shape > 0);
    const int finish = std::clamp(n_shapes, 1, line_count);
    using Span = std::pair<u32, u32>;
    std::vector<Span> runs((size_t)(finish - std::min(begin, finish)) * keys);
    std::vector<Info> tables[line_count];
    std::vector<u64> contexts[line_count];
    u64 omit[line_count]{};
    u32 holes_by_line[line_count]{};
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1)
#endif
    for (int sh = begin; sh < finish; ++sh) {
        const int line = sh - begin;
        const int a = lines[sh][0], b = lines[sh][1], c = lines[sh][2];
        auto* ranges = runs.data() + (size_t)line * keys;
        auto& hot = tables[line];
        std::vector<double> placement((size_t)max_flen + 1);
        // A segment of length l has m-l+1 query starts, rem[l] target
        // starts, and l-c subwindows long enough for this projection.
        double D = 0, H = 0, C = 0, J = 0;
        for (int l = c + 1; l <= max_flen; ++l) {
            H += rem[l];
            D += H;
            J += (l - c) * rem[l];
            C += J;
            placement[l] = D > 0 ? std::log(((l - c) * rem[c + 1] / eligible[c + 1]) * (D / C)) + penalty : 0.;
        }
        const int sb = 4 * (4 + a), sc2 = 4 * (4 + b), sd = 4 * (4 + c);
        omit[line] = (15ULL << 16) | (15ULL << sb) | (15ULL << sc2) | (15ULL << sd);
        auto each = [&](auto add) {
            for (i64 r = 0; r < Nf; ++r) {
                i64 d = f_off[r];
                const u8* p = f_aa.data() + d;
                int n = (int)(f_off[r + 1] - d);
                const auto& law = laws[r];
                const double* gain = law.gain;
                const double available = require_expected ? law.expected : law.attainable;
                for (int i = 0; i < n - c; ++i) {
                    const u32 key = key4(p + i, a, b, c);
                    if (key == keys) continue;
                    const int eff_l = (track_orf_span && orf_span[(size_t)(d + i)] > c) ? std::min(n, (int)orf_span[(size_t)(d + i)]) : n;
                    const double extra = gain[p[i]] + gain[p[i + a]] + gain[p[i + b]] + gain[p[i + c]] - placement[eff_l];
                    const int valid = 12 - tally(mark_unknown(qwords[d + i]));
                    if (prior[d + i] + extra + valid * available < 0) continue;
                    add(key, (u32)r, (u32)i, qwords[d + i], -prior[d + i] - extra, valid);
                }
            }
        };
        each([&](u32 key, u32, u32, u64, double, int) { ++ranges[key].second; });
        u32 total = 0, hole_cnt = 0;
        for (u32 k = 0; k < keys; ++k) {
            const u32 n = ranges[k].second;
            ranges[k] = {total, total};
            total += n;
            hole_cnt += (n == 0);
        }
        holes_by_line[line] = hole_cnt;
        hot.resize(total);
        // The final four-lane load may read three unused words.
        contexts[line].resize((size_t)total + 3);
        each([&](u32 key, u32 r, u32 i, u64 ctx, double target, int valid) {
            const Law& law = laws[r];
            u32 rk = law.rank(target), h = 0;
            while ((int)h <= valid && law.gate[12 - valid][h] < rk) ++h;
            const u64 tag = (u64(h) << 16) | (u64(rk & 15) << sb) | (u64(rk >> 4) << sc2);
            const u32 position = ranges[key].second++;
            contexts[line][position] = (ctx & ~omit[line]) | tag;
            hot[position] = {r, i};
        });
    }
    TripleSets triples;
    if (begin == 1 && finish == line_count) {
        // Cost model only: estimate empty windows under independent uniform
        // lookups, and amortize the single-threaded bitset build against block
        // residue count and thread parallelism so small blocks skip cleanly.
        double empty = 1.0;
        for (int s = 0; s < finish - begin; ++s) {
            empty *= double(holes_by_line[s]) / double(keys);
        }
        const double saved_per_res = double(finish - begin) * empty - 2.0;
        if (saved_per_res > 0.0 && Nt > 0 &&
            double(t_offsets[Nt]) * saved_per_res > double(finish - begin) * double(keys) * 4.0 * double(n_threads)) {
            triples.build(runs);
        }
    }
    {
        constexpr i64 T_CHUNK = 32768;
        for (i64 t_lo = 0; t_lo < Nt; t_lo += T_CHUNK) {
            i64 t_hi = std::min(Nt, t_lo + T_CHUNK);
            // One winner per query and target. Bound temporary bins even
            // when every query matches every target in a dense family.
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
                    u64 ctx = ctx_first(t, n, 15);
                    // Bound the scratch footprint also for a single very long target.
                    const int tile = 256;
                    for (int base = 0; base < n - 4;) {
                        const int last = base + std::min(tile, n - 4 - base);
                        size_t tail = 0;
                        if (rows.size() < (size_t)tile * line_count) rows.resize((size_t)tile * line_count);
                        u8 flags[tile];
                        if(!triples.a.empty()) triples.probe<tile>(t+base,n-base,last-base,flags);
                        for (int j = base; j < last; ++j) {
                            ctx = ctx_roll(ctx, t, (i64)j + 11, n, 15);
                            if (!triples.a.empty() && !flags[j-base]) continue;
                            const u8* p = t + j;
                            auto push = [&](u32 b, u32 key) {
                                const u32 k = b * keys + key;
                                const auto& range = runs[k];
                                if (!contexts[b].empty()) __builtin_prefetch(contexts[b].data() + range.first);
                                rows[tail] = {ctx, (u32)j, b, range.first, range.second};
                                tail += (range.first != range.second);
                            };
                            if (begin == 1 && finish == line_count && n - j >= 8 &&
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
                                for (int sh = begin; sh < finish; ++sh) {
                                    if (n - j <= lines[sh][2]) continue;
                                    const u32 key = key4(p, lines[sh][0], lines[sh][1], lines[sh][2]);
                                    if (key != keys) push(sh - begin, key);
                                }
                            }
                        }
                        base = last;
                        auto accept = [&](const Probe& row, size_t k) {
                            const u32 j = row.j;
                            const auto v = tables[row.line][k];
                            const int c = lines[begin + row.line][2];
                            u32 fi = v.fi, qi = n_fr == 1 ? fi : fi / 3;
                            int fp = (int)v.pos;
                            auto& memo = tw.covers[fi];
                            const int diag = fp - (int)j;
                            if (cover && memo.target == ti && memo.diagonal == diag && memo.through >= (int)j)
                                return;
                            int fl = (int)(f_off[fi + 1] - f_off[fi]);
                            const u8* p = f_aa.data() + f_off[fi];
                            int end_tp;
                            memo.target = (int)ti;
                            memo.diagonal = diag;
                            int sc = ungapped_xdrop_s1_end(
                                p, fl, fp, t, n, j, c + 1, xdrop, b62_32, end_tp, cover ? &memo.through : nullptr);
                            if (sc < kth_thr[qi])
                                return;
                            i16 s = (i16)std::min(32767, sc);
                            if (s == kth_thr[qi] && tie[ti] > kth_tie[qi]) return;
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
                        auto scalar = [&](const Probe& row) {
                            const u32 line = row.line;
                            const Span range{row.lo, row.hi};
                            const auto& hot = tables[line];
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
                                for (u32 i = range.first; i < range.second; ++i) {
                                    const u64 word = words[i];
                                    const int eq = tally(mark_equal((word ^ row.ctx) | omit[line]));
                                    const int missing = tally(mask | (mark_unknown(word) & ~omit[line]));
                                    const u32 need = (u32)(((word >> sb) & 15) | (((word >> sc2) & 15) << 4));
                                    if (laws[hot[i].fi].gate[missing][eq] >= need)
                                        accept(row, i);
                                }
                            }
                        };
#if defined(PARALLAX_X86_RUNTIME_AVX2)
                        if (wide_probes) {
                            extend_rows(rows.data(), tail, contexts, omit, accept, scalar);
                            continue;
                        }
#endif
                        for (size_t v = 0; v < tail; ++v) scalar(rows[v]);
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
                        auto& bin = tw.bins[qi & (N_BINS - 1)];
                        i64 j = ti;
                        do {
                            bin.push_back({qi, {(i32)j, tw.best_s[qi], tw.best_qp[qi], tw.best_tp[qi]}});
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
            if (t_hi < Nt && std::accumulate(retained.begin(), retained.end(), i64(0)) > capacity) return -1;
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
        for (int k = 0; k < cnt; ++k) {
            dst_t[k] = vec[(size_t)k].t_idx;
            dst_s[k] = vec[(size_t)k].score;
            dst_p[k] = vec[(size_t)k].q_pos;
            dst_tp[k] = vec[(size_t)k].t_pos;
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
extern "C" void fast_cpu_length_normalizer(i64 n, const i64* lengths, const i64* counts,
                                             i64 m, const i64* query, double* out) {
    i64 total = 0;
    std::vector<double> root(n);
    for (i64 j = 0; j < n; ++j) {
        total += counts[j];
        root[j] = std::sqrt((double)lengths[j]);
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (i64 i = 0; i < m; ++i) {
        const double r = std::sqrt((double)query[i]);
        auto next = std::lower_bound(root.begin(), root.end(), r);
        double gap = next == root.end() ? INFINITY : *next - r;
        if (next != root.begin()) gap = std::min(gap, r - *(next-1));
        const double shift = gap * gap;
        double sum = 0.;
        for (i64 j = 0; j < n; ++j) {
            const double d = r - root[j];
            sum += counts[j] * std::exp(shift - d*d);
        }
        out[i] = shift + std::log(total / sum);
    }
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
                                    const double* excess, double* result, const double* norm, double* update,
                                    const i32* hits, const i64* starts_data, const u8* packed) {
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
            trace((i32)s, pt[k], qp[k], tp[k], tmp, &scratch);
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
                    const double z = dose[j-first] * std::exp(norm[j] - d*d);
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
extern "C" void fast_cpu_local_alignment(i64 n, const i32* pq, const i32* pt, const i32* qp, const i32* tp,
                                         const i64* qo, const u8* qa, int stride, const i64* to, const u8* ta,
                                         int band, int go, int ge, int fs, int stop_pen, float* scores,
                                         double* dependence, i32* offset, i32* span, i32* alignments,
                                         i64* starts_data, u8* packed) {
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
            trace(s, pt[k], qp[k], tp[k], dst, &path);
            if (starts_data && packed)
                starts_data[k] = BackwardPaths::save(path, dst[1], packed, starts_data[n], cursor);
            offset[k] = dst[0];
            span[k] = dst[1] - dst[0] + 1;
            scores[k] = dst[9] * 0.34657359027997264f;
            const int step = stride;
            for (auto p : path) ++phases[k].used[(p.i - dst[0]) % step];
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

// Both inputs are packed in descending score and canonical target order.
// A candidate can occur in both: retain only the first (the direct
// observation if both scores tie). Empty rows require no special handling.
extern "C" void fast_cpu_merge_anchors(i64 n, int k, const u32* tie, const i32* at, const i16* as,
                                       const i32* aq, const i32* ap, const i32* ac, const i32* bt,
                                       const i16* bs, const i32* bq, const i32* bp, const i32* bc, i32* ot,
                                       i16* os, i32* oq, i32* op, i32* oc, const i32* floor, const i32* panel) {
    // For each row the two inputs jointly own ac[i]+bc[i] output slots.
    // Merge first in disjoint slices; then compact each column in-place.
    std::vector<i64> astart((size_t)n + 1), bstart((size_t)n + 1);
    for (i64 i = 0; i < n; ++i) {
        astart[i + 1] = astart[i] + ac[i];
        bstart[i + 1] = bstart[i] + bc[i];
    }
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<i32> seen;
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
            i64 r = start;
            while (a < ea || b < eb) {
                const bool first = b == eb || (a < ea && (as[a] > bs[b] || (as[a] == bs[b] && tie[at[a]] <= tie[bt[b]])));
                const i64 j = first ? a++ : b++;
                const i16 score = first ? as[j] : bs[j];
                if (r - start >= (panel ? std::max(1, panel[i]) : k) && (!floor || score < floor[i])) break;
                const i32 t = first ? at[j] : bt[j];
                size_t slot = ((u32)t * 2654435761u) & (buckets - 1);
                while (seen[slot] != -1 && seen[slot] != t) slot = (slot + 1) & (buckets - 1);
                if (seen[slot] == t) continue;
                seen[slot] = t;
                ot[r] = t;
                os[r] = score;
                oq[r] = first ? aq[j] : bq[j];
                op[r] = first ? ap[j] : bp[j];
                ++r;
            }
            oc[i] = (i32)(r - start);
        }
    }
    i64 dest = 0;
    for (i64 i = 0; i < n; ++i) {
        const i64 src = astart[i] + bstart[i];
        auto compact = [&](auto* x) {
            if (dest != src && oc[i])
                std::memmove(x + dest, x + src, (size_t)oc[i] * sizeof(*x));
        };
        compact(ot);
        compact(os);
        compact(oq);
        compact(op);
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
                                              u8* surrogate, double* association) {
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
                trace((int)s, pt[k], qp[k], tp[k], dst, &path);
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
    const double* scales, double rate, const double* transfer, const double* profile,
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
        const double full = joint * std::exp(scales[qi[i]] - d*d);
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
