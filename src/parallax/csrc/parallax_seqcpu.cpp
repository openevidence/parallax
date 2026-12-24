// PARALLAX Sequence-Only Fast CPU Native Engine (ABI v7)
// - Portable across Linux x86_64 (runtime CPUID AVX2 dispatch, zero global -mavx2!),
//   Linux aarch64, and macOS Apple Silicon (exact bit-identical scalar fallback).
// - Zero heuristics, exact NCBI BLOSUM62 half-bit arithmetic, deterministic tie-breaking.
// Compiled with: -O3 -fPIC -shared -fopenmp -std=c++17 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <atomic>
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

extern "C" int32_t parallax_seqcpu_abi_version() { return 7; }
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
    int span, int xdrop, const int8_t b62_32[1024], int& out_end_tp
) {
    if (span <= 0 || qp < 0 || tp < 0 || qp + span > qlen || tp + span > tlen) { out_end_tp = tp; return 0; }
    int cur = 0, best_f = 0;
    const int max_f = std::min(qlen - qp, tlen - tp);
    const u8* __restrict__ qf = q + qp;
    const u8* __restrict__ tf = t + tp;
    int d = 0;
    const int lim0 = std::min(span, max_f);
    for (; d < lim0; ++d) {
        cur += (int)b62_32[((int)qf[d] << 5) | (int)tf[d]];
        if (cur > best_f) best_f = cur;
    }
    for (; d < max_f; ++d) {
        cur += (int)b62_32[((int)qf[d] << 5) | (int)tf[d]];
        if (cur > best_f) best_f = cur;
        else if (best_f - cur > xdrop) { ++d; break; }
    }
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
    #pragma omp parallel for schedule(static)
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
        #pragma omp parallel
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            auto& myp = thr_part[tid];
            #pragma omp for schedule(dynamic, 64)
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

        #pragma omp parallel for schedule(dynamic, 1)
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
        #pragma omp parallel for schedule(static)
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

            #pragma omp parallel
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

                #pragma omp for schedule(dynamic, 128)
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

            #pragma omp parallel for schedule(dynamic, 1)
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

    #pragma omp parallel for schedule(dynamic, 32)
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
    #pragma omp parallel for schedule(static)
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
    #pragma omp parallel for schedule(static)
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
                            BandWalk& walk, i32* dst) {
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
                          BandScratch& mem, i32* dst) {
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
    const int tile = Trace ? band_block_length(rows, state) : rows;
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
                                 mem.h.data() + 1, pitch, lo, start, best, walk, dst)) return INT16_MAX;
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
    #pragma omp parallel
    {
#if defined(PARALLAX_X86_RUNTIME_AVX2)
        BandScratch mem;
#endif
        std::vector<i32> H_ring, F_ring;
        #pragma omp for schedule(dynamic, 32)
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

extern "C" void fast_cpu_sw_b62_banded_traceback(
    i64 P, const i32* pair_q, const i32* pair_t, const i32* pair_qpos, const i32* pair_tpos,
    const i64* q_offsets, const u8* q_aa_flat, int q_stride,
    const i64* t_offsets, const u8* t_aa_flat,
    int half_band, int go, int ge, int fs, int stop_pen, i32* out_tb
) {
    if (P <= 0) return;
    const int step = q_stride;
    const int NEG = -1000000;
    const int BW = 2 * half_band + 1;
#if defined(PARALLAX_X86_RUNTIME_AVX2)
    const bool vectorized = band_avx2_enabled(q_stride, half_band, go, ge, fs, stop_pen);
    const BandRows scores(vectorized ? stop_pen : 0);
#endif
    #pragma omp parallel
    {
        std::vector<u8> tr;
        std::vector<i32> H_ring, F_ring;
#if defined(PARALLAX_X86_RUNTIME_AVX2)
        BandScratch mem;
#endif
        #pragma omp for schedule(dynamic, 16)
        for (i64 k = 0; k < P; ++k) {
            i32* dst = out_tb + k * 10;
            i32 qi = pair_q[k], ti = pair_t[k];
            const u8* q = q_aa_flat + q_offsets[qi];
            int Lq = (int)(q_offsets[qi + 1] - q_offsets[qi]);
            const u8* t = t_aa_flat + t_offsets[ti];
            int Lt = (int)(t_offsets[ti + 1] - t_offsets[ti]);
            int aqp = (int)pair_qpos[k], atp = (int)pair_tpos[k];
#if defined(PARALLAX_X86_RUNTIME_AVX2)
            if (vectorized) {
                const int v = q_stride == 3
                    ? sw_band_prefix<true, 3>(q, Lq, t, Lt, scores, aqp, atp, half_band, go, ge, fs, mem, dst)
                    : sw_band_prefix<true, 1>(q, Lq, t, Lt, scores, aqp, atp, half_band, go, ge, fs, mem, dst);
                if (v < INT16_MAX) continue;
            }
#endif
            if (Lq <= 0 || Lt <= 0) { for (int z = 0; z < 10; ++z) dst[z] = 0; continue; }
            int i_lo = std::max(0, aqp - (atp + half_band) * step - step);
            int i_hi = std::min(Lq - 1, aqp + (Lt - 1 - atp + half_band) * step + step);
            int n_rows = i_hi - i_lo + 1;
            if (n_rows <= 0) { for (int z = 0; z < 10; ++z) dst[z] = 0; continue; }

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
            if (best <= 0) { for (int z = 0; z < 10; ++z) dst[z] = 0; continue; }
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
    #pragma omp parallel
    {
#if defined(PARALLAX_X86_RUNTIME_AVX2)
        std::vector<i16> prof, H_ring, F_ring;
#endif
        #pragma omp for schedule(dynamic, 1)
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
    #pragma omp parallel for schedule(static)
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
        #pragma omp parallel for schedule(static)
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
        #pragma omp parallel for schedule(static)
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
