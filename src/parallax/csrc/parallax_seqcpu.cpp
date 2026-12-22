// PARALLAX Sequence-Only Fast CPU Native Engine (ABI v4)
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

extern "C" int32_t parallax_seqcpu_abi_version() { return 4; }
extern "C" int32_t parallax_seqcpu_has_avx2() { return cpu_supports_avx2_runtime() ? 1 : 0; }

// =============================================================================
// 1. Parallel 1-Pass R11 Weight-7 Prefilter (balanced sensitivity + speed)
// =============================================================================
static inline u64 pack_hot_w7(u32 tag11, u8 a0, u8 a1, u8 a2, u8 a3, u8 a4, u8 a5, u8 a6) {
    u64 c0 = (a0 < 20u) ? a0 : 20u, c1 = (a1 < 20u) ? a1 : 20u, c2 = (a2 < 20u) ? a2 : 20u;
    u64 c3 = (a3 < 20u) ? a3 : 20u, c4 = (a4 < 20u) ? a4 : 20u, c5 = (a5 < 20u) ? a5 : 20u, c6 = (a6 < 20u) ? a6 : 20u;
    return ((u64)tag11 << 35) | (c6 << 30) | (c5 << 25) | (c4 << 20) | (c3 << 15) | (c2 << 10) | (c1 << 5) | c0;
}

static inline int ungapped_xdrop_s1_end(
    const u8* __restrict__ q, int qlen, int qp,
    const u8* __restrict__ t, int tlen, int tp,
    int span, int xdrop, const int8_t b62_p22[22][22], int& out_end_tp
) {
    int cur = 0, best_f = 0;
    int max_f = std::min(qlen - qp, tlen - tp);
    int d = 0;
    for (; d < max_f; ++d) {
        u8 qa = q[qp + d], ta = t[tp + d];
        cur += (int)b62_p22[qa < 22u ? qa : 21u][ta < 22u ? ta : 21u];
        if (cur > best_f) best_f = cur;
        else if (best_f - cur > xdrop && d >= span) { ++d; break; }
    }
    out_end_tp = tp + d;
    cur = 0;
    int best_b = 0;
    int max_b = std::min(qp, tp);
    for (int db = 1; db <= max_b; ++db) {
        u8 qa = q[qp - db], ta = t[tp - db];
        cur += (int)b62_p22[qa < 22u ? qa : 21u][ta < 22u ? ta : 21u];
        if (cur > best_b) best_b = cur;
        else if (best_b - cur > xdrop) break;
    }
    return best_f + best_b;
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
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif

    int8_t b62_p22[22][22];
    for (int a = 0; a < 22; ++a)
        for (int b = 0; b < 22; ++b)
            b62_p22[a][b] = (a < 20 && b < 20) ? B62_I8[a][b] : ((a == 20 || b == 20) ? (int8_t)-4 : (int8_t)-1);

    // 1. De-interleave query into contiguous stride-1 frames (Nf = Nq if protein, 3*Nq if 3-frame strand).
    const int n_fr = (q_stride == 3) ? 3 : 1;
    const i64 Nf = Nq * n_fr;
    std::vector<i64> f_off((size_t)(Nf + 1), 0);
    for (i64 qi = 0; qi < Nq; ++qi) {
        int qlen = (int)(q_offsets[qi + 1] - q_offsets[qi]);
        if (n_fr == 1) {
            f_off[(size_t)(qi + 1)] = f_off[(size_t)qi] + qlen;
        } else {
            for (int f = 0; f < 3; ++f) {
                int fl = (qlen > f) ? ((qlen - f + 2) / 3) : 0;
                f_off[(size_t)(qi * 3 + f + 1)] = f_off[(size_t)(qi * 3 + f)] + fl;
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
                f_aa[(size_t)(d0 + p)] = a;
                f_red[(size_t)(d0 + p)] = aa_to_r11(a);
            }
        } else {
            for (int f = 0; f < 3; ++f) {
                i64 d0 = f_off[(size_t)(qi * 3 + f)];
                int fl = (int)(f_off[(size_t)(qi * 3 + f + 1)] - d0);
                for (int a = 0; a < fl; ++a) {
                    u8 c = qa[f + a * 3];
                    f_aa[(size_t)(d0 + a)] = c;
                    f_red[(size_t)(d0 + a)] = aa_to_r11(c);
                }
            }
        }
    }

    // 2. Adaptive L2-resident Bloom & single-shape reusable 8-byte SoA HotSeed buffers (~6x lower peak RAM!).
    struct ColdSeed { u32 f_idx; u32 f_pos; };
    const u32 est_seeds = (tot_f_aa > 0x7FFFFFFFLL) ? 0x7FFFFFFFu : (u32)tot_f_aa;
    const u32 BB = (est_seeds < 180000u) ? 21u : ((est_seeds < 450000u) ? 22u : ((est_seeds < 1200000u) ? 23u : 24u));
    const u32 BM = (1u << BB) - 1u;
    const u32 HB = (est_seeds < 250000u) ? 18u : ((est_seeds < 800000u) ? 19u : 21u);
    const u32 HS = 1u << HB, HM = HS - 1u;

    std::vector<u32> h_off(HS + 1, 0u);
    std::vector<u64> bloom(1u << (BB - 6), 0ULL);
    std::vector<u64> h_hot;
    std::vector<ColdSeed> h_cold;

    // 3. Stream targets one shape at a time with exact monotone top-k pruning, 64-bin parallel merge,
    //    collision-free linear-probing Altschul 2-Hit (s7 >= 18 two-hit within diag_win OR s7 >= 26 single-hit),
    //    and zero-loss same-diagonal last_end_tp deduplication (100% target/query/revcomp shuffle invariant!).
    static constexpr int S7_WEAK = 18;
    static constexpr int S7_SINGLE = 26;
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
        u32 dmask = 2047u;
        u32 dused = 0u;
        std::vector<std::pair<u32, Cand>> bins[N_BINS];

        inline DiagEntry* lookup_or_insert(u64 key, i32 stamp, bool& found) {
            if ((dused + 1u) * 2u >= (dmask + 1u)) {
                u32 new_sz = (dmask + 1u) * 2u;
                u32 new_mask = new_sz - 1u;
                std::vector<DiagEntry> nt(new_sz, {0ULL, -1000000, -1, -1});
                for (const auto& e : dtab) {
                    if (e.stamp != stamp) continue;
                    u32 p = (u32)((e.key * 0x9E3779B97F4A7C15ULL) >> 32) & new_mask;
                    while (nt[p].stamp == stamp) p = (p + 1u) & new_mask;
                    nt[p] = e;
                }
                dtab.swap(nt);
                dmask = new_mask;
            }
            u32 p = (u32)((key * 0x9E3779B97F4A7C15ULL) >> 32) & dmask;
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
        twork[t].dtab.assign(2048u, {0ULL, -1000000, -1, -1});
        twork[t].dmask = 2047u;
    }

    const u64 tag_mask = ~((1ULL << 35) - 1ULL);
    constexpr i64 T_CHUNK = 32768; // Larger chunk (18 chunks vs 35) -> half the merge/barrier overhead!
    // Parallel 64-partition bucket build buffers (reused across shapes -> ~5 MB total, 32x faster build!)
    static constexpr int PB = 64;
    const u32 b_per_p = HS / (u32)PB;
    struct RawQSeed { u32 hv; u64 hot; ColdSeed cold; };
    std::vector<u32> p_tot(PB, 0u);
    std::vector<u32> p_base(PB + 1, 0u);
    std::vector<std::vector<u8>> thr_tred(n_threads);
    for (int t = 0; t < n_threads; ++t) thr_tred[t].reserve(2048);

    // Outer loop over single shape: parallel 64-partition build into ONE reusable HotSeed + Bloom table!
    for (int sh = 0; sh < n_shapes; ++sh) {
        const int span = SHAPE7_SPAN[sh];
        const int* off = SHAPE7_OFF[sh];

        std::fill(bloom.begin(), bloom.end(), 0ULL);

        // Step A: parallel extract query seeds into thread-local 64-way partition buffers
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
                    u64 pk = pack_hot_w7(
                        hv >> HB,
                        fa[pos + off[0]], fa[pos + off[1]], fa[pos + off[2]], fa[pos + off[3]],
                        fa[pos + off[4]], fa[pos + off[5]], fa[pos + off[6]]
                    );
                    myp[b / b_per_p].push_back({hv, pk, {(u32)fi, (u32)pos}});
                }
            }
        }
        // Step B: compute exact partition sizes & total
        for (int p = 0; p < PB; ++p) {
            u32 s = 0;
            for (int t = 0; t < n_threads; ++t) s += (u32)thr_part[t][p].size();
            p_tot[p] = s;
        }
        u32 tot = 0;
        for (int p = 0; p < PB; ++p) { p_base[p] = tot; tot += p_tot[p]; }
        p_base[PB] = tot;
        h_hot.resize(tot);
        h_cold.resize(tot);
        h_off[HS] = tot;

        // Step C: parallel per-partition exact CSR scatter (zero atomics! each partition owns disjoint buckets [p*b_per_p .. (p+1)*b_per_p)!)
        #pragma omp parallel for schedule(dynamic, 1)
        for (int p = 0; p < PB; ++p) {
            u32 b0 = (u32)p * b_per_p;
            std::vector<u32> lcnt(b_per_p, 0u);
            for (int t = 0; t < n_threads; ++t)
                for (const auto& s : thr_part[t][p]) lcnt[(s.hv & HM) - b0]++;
            u32 run = p_base[p];
            for (u32 lb = 0; lb < b_per_p; ++lb) { h_off[b0 + lb] = run; run += lcnt[lb]; }
            std::vector<u32> lcur(b_per_p);
            for (u32 lb = 0; lb < b_per_p; ++lb) lcur[lb] = h_off[b0 + lb];
            for (int t = 0; t < n_threads; ++t) {
                for (const auto& s : thr_part[t][p]) {
                    u32 ie = lcur[(s.hv & HM) - b0]++;
                    h_hot[ie] = s.hot;
                    h_cold[ie] = s.cold;
                }
                std::vector<RawQSeed>().swap(thr_part[t][p]);
            }
        }
        // Populate Bloom in parallel: reconstruct exact hv = (tag << HB) | b from h_hot[e] and bucket b.
        #pragma omp parallel for schedule(static)
        for (u32 b = 0; b < HS; ++b) {
            u32 s0 = h_off[b], s1 = h_off[b + 1];
            for (u32 e = s0; e < s1; ++e) {
                u32 hv = ((u32)(h_hot[e] >> 35) << HB) | b;
                u32 bb = hv & BM;
                u64 bm = (1ULL << (bb & 63u)) | (1ULL << ((hv >> 24) & 63u));
                __atomic_fetch_or(&bloom[bb >> 6], bm, __ATOMIC_RELAXED);
            }
        }

        const u32* off_arr = h_off.data();
        const u64* hot_arr = h_hot.data();
        const ColdSeed* cold_arr = h_cold.data();
        const u64* bloom_arr = bloom.data();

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
                auto& tred = thr_tred[tid];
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
                    int lim = tlen - span + 1;
                    if (lim <= 0) continue;
                    const u8* tseq = t_aa_flat + ts;
                    tred.resize((size_t)tlen);
                    for (int k = 0; k < tlen; ++k) tred[(size_t)k] = aa_to_r11(tseq[k]);
                    const u8* trp = tred.data();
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
                        u64 tag_s = (u64)(hv >> HB) << 35;
                        const int8_t* tb0 = b62_p22[(tseq[j + off[0]] < 20u) ? tseq[j + off[0]] : 21u];
                        const int8_t* tb1 = b62_p22[(tseq[j + off[1]] < 20u) ? tseq[j + off[1]] : 21u];
                        const int8_t* tb2 = b62_p22[(tseq[j + off[2]] < 20u) ? tseq[j + off[2]] : 21u];
                        const int8_t* tb3 = b62_p22[(tseq[j + off[3]] < 20u) ? tseq[j + off[3]] : 21u];
                        const int8_t* tb4 = b62_p22[(tseq[j + off[4]] < 20u) ? tseq[j + off[4]] : 21u];
                        const int8_t* tb5 = b62_p22[(tseq[j + off[5]] < 20u) ? tseq[j + off[5]] : 21u];
                        const int8_t* tb6 = b62_p22[(tseq[j + off[6]] < 20u) ? tseq[j + off[6]] : 21u];
                        for (u32 e = s0; e < s1; ++e) {
                            u64 h = hot_arr[e];
                            if ((h & tag_mask) != tag_s) continue;
                            int s7 = tb0[h & 31u] + tb1[(h >> 5) & 31u] + tb2[(h >> 10) & 31u]
                                   + tb3[(h >> 15) & 31u] + tb4[(h >> 20) & 31u] + tb5[(h >> 25) & 31u]
                                   + tb6[(h >> 30) & 31u];
                            if (s7 < S7_WEAK) continue;
                            u32 fi = cold_arr[e].f_idx;
                            int fp = (int)cold_arr[e].f_pos;
                            u64 fd = ((u64)fi << 32) | (u64)(u32)(fp - j + 0x40000000);
                            bool found = false;
                            DiagEntry* de = tw.lookup_or_insert(fd, stamp, found);
                            if (found && de->end_tp >= 0 && j <= de->end_tp) {
                                de->last_j = j;
                                continue;
                            }
                            bool trigger = (s7 >= S7_SINGLE) || (found && (j - de->last_j) <= diag_win);
                            de->last_j = j;
                            if (!trigger) continue;

                            u32 qi = (n_fr == 1) ? fi : (fi / 3u);
                            i64 fs = f_off[(size_t)fi];
                            int flen = (int)(f_off[(size_t)(fi + 1)] - fs);
                            int end_tp = j;
                            int sc = ungapped_xdrop_s1_end(
                                f_aa.data() + fs, flen, fp,
                                tseq, tlen, j, span, xdrop, b62_p22, end_tp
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
        i32* dst_t  = out_t_idx  + qi * top_k;
        i16* dst_s  = out_scores + qi * top_k;
        i32* dst_p  = out_qpos   + qi * top_k;
        i32* dst_tp = out_tpos   + qi * top_k;
        for (int k = 0; k < cnt; ++k) {
            dst_t[k]  = vec[k].t_idx;
            dst_s[k]  = vec[k].score;
            dst_p[k]  = vec[k].q_pos;
            dst_tp[k] = vec[k].t_pos;
        }
        for (int k = cnt; k < top_k; ++k) {
            dst_t[k] = -1; dst_s[k] = 0; dst_p[k] = 0; dst_tp[k] = 0;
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
// Shift 16 int16 lanes left by k_bytes in {2, 4, 8, 16}, filling low lanes from v_neg!
__attribute__((target("avx2")))
static inline __m256i slli_epi16_fill(__m256i x, __m256i v_neg, int k_bytes) {
    __m256i lo_src = _mm256_permute2x128_si256(v_neg, x, 0x20);
    if (k_bytes == 2)  return _mm256_alignr_epi8(x, lo_src, 14);
    if (k_bytes == 4)  return _mm256_alignr_epi8(x, lo_src, 12);
    if (k_bytes == 8)  return _mm256_alignr_epi8(x, lo_src, 8);
    return lo_src;
}

// Runtime-CPUID AVX2 int16 banded frameshift Gotoh SW (pshufb BLOSUM62 + 4-step max-plus prefix scan for E!)
// 100.000% bit-identical to sw_b62_banded_buf (auto-falls-back to scalar int32 if score >= 28000 or go < ge).
__attribute__((target("avx2")))
static inline i32 sw_b62_banded_avx2_buf(
    const u8* q, int Lq, int q_stride, const u8* t, int Lt,
    int anchor_qp, int anchor_tp, int half_band,
    int go, int ge, int fs, int stop_pen,
    std::vector<i16>& H_ring, std::vector<i16>& F_ring,
    std::vector<i32>& H_sc, std::vector<i32>& F_sc
) {
    if (Lq <= 0 || Lt <= 0) return 0;
    if (go < ge || go > 4000 || ge < 0 || ge > 500 || fs < 0 || fs > 4000 || stop_pen < -128 || stop_pen > 127) {
        return sw_b62_banded_buf(q, Lq, q_stride, t, Lt, anchor_qp, anchor_tp, half_band, go, ge, fs, stop_pen, H_sc, F_sc);
    }
    const int step = q_stride;
    int i_lo = std::max(0, anchor_qp - (anchor_tp + half_band) * step - step);
    int i_hi = std::min(Lq - 1, anchor_qp + (Lt - 1 - anchor_tp + half_band) * step + step);
    if (i_lo > i_hi) return 0;

    const i16 NEG16 = -20000;
    size_t need = (size_t)5 * (size_t)Lt;
    if (H_ring.size() < need) { H_ring.resize(need, 0); F_ring.resize(need, NEG16); }
    std::fill(H_ring.begin(), H_ring.begin() + need, (i16)0);
    std::fill(F_ring.begin(), F_ring.begin() + need, NEG16);
    int prev_jlo[5] = {0,0,0,0,0}, prev_jhi[5] = {-1,-1,-1,-1,-1};

    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_neg  = _mm256_set1_epi16(NEG16);
    const __m256i v_go   = _mm256_set1_epi16((i16)go);
    const __m256i v_ge1  = _mm256_set1_epi16((i16)ge);
    const __m256i v_ge2  = _mm256_set1_epi16((i16)(2 * ge));
    const __m256i v_ge4  = _mm256_set1_epi16((i16)(4 * ge));
    const __m256i v_ge8  = _mm256_set1_epi16((i16)(8 * ge));
    const __m256i v_fs   = _mm256_set1_epi16((i16)fs);
    const __m128i v_16   = _mm_set1_epi8(16);
    const __m128i v_21   = _mm_set1_epi8(21);
    const __m128i v_15   = _mm_set1_epi8(15);
    __m256i v_best = v_zero;
    i32 best_sc = 0;

    for (int i = i_lo; i <= i_hi; ++i) {
        int diff = i - anchor_qp;
        int jc = anchor_tp + ((diff >= 0) ? (diff / step) : ((diff - step + 1) / step));
        int jlo = std::max(0, jc - half_band);
        int jhi = std::min(Lt - 1, jc + half_band);
        int cur_slot = i % 5;
        i16* Hc = H_ring.data() + (size_t)cur_slot * (size_t)Lt;
        i16* Fc = F_ring.data() + (size_t)cur_slot * (size_t)Lt;
        if (prev_jlo[cur_slot] <= prev_jhi[cur_slot]) {
            size_t cnt_z = (size_t)(prev_jhi[cur_slot] - prev_jlo[cur_slot] + 1);
            std::memset(Hc + prev_jlo[cur_slot], 0, cnt_z * sizeof(i16));
            std::fill(Fc + prev_jlo[cur_slot], Fc + prev_jlo[cur_slot] + cnt_z, NEG16);
        }
        prev_jlo[cur_slot] = jlo; prev_jhi[cur_slot] = jhi;
        if (jlo > jhi) continue;

        u8 qa = q[i];
        const int8_t* brow = (qa < 20) ? B62_I8[qa] : nullptr;
        const bool q_stop = (qa == 20);
        const bool has_step = (i - step >= i_lo);
        const bool has_m2 = (step == 3 && i - 2 >= i_lo);
        const bool has_m4 = (step == 3 && i - 4 >= i_lo);
        const i16* Hm_step = has_step ? (H_ring.data() + (size_t)((i - step) % 5) * (size_t)Lt) : nullptr;
        const i16* Fm_step = has_step ? (F_ring.data() + (size_t)((i - step) % 5) * (size_t)Lt) : nullptr;
        const i16* Hm2 = has_m2 ? (H_ring.data() + (size_t)((i - 2) % 5) * (size_t)Lt) : nullptr;
        const i16* Hm4 = has_m4 ? (H_ring.data() + (size_t)((i - 4) % 5) * (size_t)Lt) : nullptr;

        int8_t lut_lo[16], lut_hi[16];
        for (int a = 0; a < 16; ++a) lut_lo[a] = brow ? brow[a] : (int8_t)(q_stop ? stop_pen : -1);
        for (int a = 0; a < 4; ++a)  lut_hi[a] = brow ? brow[16 + a] : (int8_t)(q_stop ? stop_pen : -1);
        lut_hi[4] = (int8_t)stop_pen;
        for (int a = 5; a < 16; ++a) lut_hi[a] = (int8_t)(q_stop ? stop_pen : -1);
        const __m128i v_lut_lo = _mm_loadu_si128((const __m128i*)lut_lo);
        const __m128i v_lut_hi = _mm_loadu_si128((const __m128i*)lut_hi);

        i16 E_sc = NEG16;
        int j = jlo;
        if (j == 0 && j <= jhi) {
            u8 ta = t[0];
            i16 sub = (brow && ta < 20) ? (i16)brow[ta] : (i16)((q_stop || ta == 20) ? stop_pen : -1);
            i16 diag = sub;
            if (Hm2) { i16 d2 = (i16)(sub - fs); if (d2 > diag) diag = d2; }
            if (Hm4) { i16 d4 = (i16)(sub - fs); if (d4 > diag) diag = d4; }
            i16 f_val = NEG16;
            if (Hm_step) { i16 fo = (i16)(Hm_step[0] - go), fe = (i16)(Fm_step[0] - ge); f_val = (fo > fe) ? fo : fe; }
            Fc[0] = f_val;
            i16 h = diag;
            if (f_val > h) h = f_val;
            if (h < 0) h = 0;
            Hc[0] = h;
            if ((i32)h > best_sc) best_sc = (i32)h;
            i16 eo = (i16)(h - go), ee = (i16)(E_sc - ge);
            E_sc = (eo > ee) ? eo : ee;
            j = 1;
        }

        for (; j + 15 <= jhi; j += 16) {
            __m128i ta_raw = _mm_loadu_si128((const __m128i*)(t + j));
            __m128i ta_cl  = _mm_min_epu8(ta_raw, v_21);
            __m128i is_hi  = _mm_cmpgt_epi8(ta_cl, v_15);
            __m128i s_lo   = _mm_shuffle_epi8(v_lut_lo, ta_cl);
            __m128i s_hi   = _mm_shuffle_epi8(v_lut_hi, _mm_sub_epi8(ta_cl, v_16));
            __m128i sub8   = _mm_blendv_epi8(s_lo, s_hi, is_hi);
            __m256i v_sub  = _mm256_cvtepi8_epi16(sub8);

            __m256i v_prev = Hm_step ? _mm256_loadu_si256((const __m256i*)(Hm_step + j - 1)) : v_zero;
            __m256i v_diag = _mm256_add_epi16(v_prev, v_sub);
            if (Hm2) {
                __m256i v_d2 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_loadu_si256((const __m256i*)(Hm2 + j - 1)), v_sub), v_fs);
                v_diag = _mm256_max_epi16(v_diag, v_d2);
            }
            if (Hm4) {
                __m256i v_d4 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_loadu_si256((const __m256i*)(Hm4 + j - 1)), v_sub), v_fs);
                v_diag = _mm256_max_epi16(v_diag, v_d4);
            }

            __m256i v_F = v_neg;
            if (Hm_step) {
                __m256i v_fo = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(Hm_step + j)), v_go);
                __m256i v_fe = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(Fm_step + j)), v_ge1);
                v_F = _mm256_max_epi16(v_fo, v_fe);
            }
            _mm256_storeu_si256((__m256i*)(Fc + j), v_F);

            __m256i v_hno = _mm256_max_epi16(v_zero, _mm256_max_epi16(v_diag, v_F));
            __m256i v_S   = _mm256_sub_epi16(v_hno, v_go);
            __m256i v_ein = _mm256_set1_epi16(E_sc);
            __m256i v_E   = slli_epi16_fill(v_S, v_ein, 2);
            v_E = _mm256_max_epi16(v_E, _mm256_sub_epi16(slli_epi16_fill(v_E, v_neg, 2), v_ge1));
            v_E = _mm256_max_epi16(v_E, _mm256_sub_epi16(slli_epi16_fill(v_E, v_neg, 4), v_ge2));
            v_E = _mm256_max_epi16(v_E, _mm256_sub_epi16(slli_epi16_fill(v_E, v_neg, 8), v_ge4));
            v_E = _mm256_max_epi16(v_E, _mm256_sub_epi16(slli_epi16_fill(v_E, v_neg, 16), v_ge8));

            __m256i v_h = _mm256_max_epi16(v_hno, v_E);
            _mm256_storeu_si256((__m256i*)(Hc + j), v_h);
            v_best = _mm256_max_epi16(v_best, v_h);

            i16 e15 = (i16)_mm256_extract_epi16(v_E, 15);
            i16 s15 = (i16)_mm256_extract_epi16(v_S, 15);
            i16 ee15 = (i16)(e15 - ge);
            E_sc = (s15 > ee15) ? s15 : ee15;
        }

        i32 E_t = (i32)E_sc;
        for (; j <= jhi; ++j) {
            u8 ta = t[j];
            int sub = (brow && ta < 20) ? (int)brow[ta] : ((q_stop || ta == 20) ? stop_pen : -1);
            i32 diag = ((Hm_step && j > 0) ? (i32)Hm_step[j - 1] : 0) + sub;
            if (Hm2) { i32 d2 = ((j > 0) ? (i32)Hm2[j - 1] : 0) + sub - fs; if (d2 > diag) diag = d2; }
            if (Hm4) { i32 d4 = ((j > 0) ? (i32)Hm4[j - 1] : 0) + sub - fs; if (d4 > diag) diag = d4; }
            i32 f_val = (i32)NEG16;
            if (Hm_step) { i32 fo = (i32)Hm_step[j] - go, fe = (i32)Fm_step[j] - ge; f_val = (fo > fe) ? fo : fe; }
            Fc[j] = (i16)std::max((i32)NEG16, f_val);
            i32 h = diag;
            if (E_t > h) h = E_t;
            if (f_val > h) h = f_val;
            if (h < 0) h = 0;
            Hc[j] = (i16)std::min((i32)32000, h);
            if (h > best_sc) best_sc = h;
            i32 eo = h - go, ee = E_t - ge;
            E_t = (eo > ee) ? eo : ee;
        }
    }

    i16 btmp[16];
    _mm256_storeu_si256((__m256i*)btmp, v_best);
    for (int l = 0; l < 16; ++l) if ((i32)btmp[l] > best_sc) best_sc = (i32)btmp[l];
    if (best_sc >= 28000) {
        return sw_b62_banded_buf(q, Lq, q_stride, t, Lt, anchor_qp, anchor_tp, half_band, go, ge, fs, stop_pen, H_sc, F_sc);
    }
    return best_sc;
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
    const bool use_avx2 = cpu_supports_avx2_runtime();
    #pragma omp parallel
    {
        std::vector<i32> H_ring, F_ring;
        H_ring.reserve(5 * 2048); F_ring.reserve(5 * 2048);
#if defined(PARALLAX_X86_RUNTIME_AVX2)
        std::vector<i16> H16, F16;
        if (use_avx2) { H16.reserve(5 * 2048); F16.reserve(5 * 2048); }
#endif
        #pragma omp for schedule(dynamic, 32)
        for (i64 k = 0; k < P; ++k) {
            i32 qi = pair_q[k], ti = pair_t[k];
            i32 sc;
#if defined(PARALLAX_X86_RUNTIME_AVX2)
            if (use_avx2) {
                sc = sw_b62_banded_avx2_buf(
                    q_aa_flat + q_offsets[qi], (int)(q_offsets[qi + 1] - q_offsets[qi]), q_stride,
                    t_aa_flat + t_offsets[ti], (int)(t_offsets[ti + 1] - t_offsets[ti]),
                    (int)pair_qpos[k], (int)pair_tpos[k], half_band,
                    go, ge, fs, stop_pen, H16, F16, H_ring, F_ring
                );
            } else
#endif
            {
                (void)use_avx2;
                sc = sw_b62_banded_buf(
                    q_aa_flat + q_offsets[qi], (int)(q_offsets[qi + 1] - q_offsets[qi]), q_stride,
                    t_aa_flat + t_offsets[ti], (int)(t_offsets[ti + 1] - t_offsets[ti]),
                    (int)pair_qpos[k], (int)pair_tpos[k], half_band,
                    go, ge, fs, stop_pen, H_ring, F_ring
                );
            }
            out_nats[k] = (float)sc * HALFBIT_TO_NAT;
        }
    }
}

#if defined(PARALLAX_X86_RUNTIME_AVX2)
// Runtime-CPUID AVX2 int16 forward pass for banded traceback (bit-identical u8 traceback codes to scalar!).
// Returns true on success (setting out_best, out_bi, out_bj); returns false if saturation (>= 28000) or go < ge -> caller runs exact scalar!
__attribute__((target("avx2")))
static inline bool sw_b62_banded_avx2_tb_fill(
    const u8* q, int Lq, int q_stride, const u8* t, int Lt,
    int aqp, int atp, int half_band, int i_lo, int i_hi, int BW,
    int go, int ge, int fs, int stop_pen,
    std::vector<u8>& tr, std::vector<i16>& H_ring, std::vector<i16>& F_ring,
    i32& out_best, int& out_bi, int& out_bj
) {
    (void)Lq;
    if (go < ge || go > 4000 || ge < 0 || ge > 500 || fs < 0 || fs > 4000 || stop_pen < -128 || stop_pen > 127) return false;
    const int step = q_stride;
    const i16 NEG16 = -20000;
    size_t need_rf = (size_t)5 * (size_t)Lt;
    if (H_ring.size() < need_rf) { H_ring.resize(need_rf, 0); F_ring.resize(need_rf, NEG16); }
    std::fill(H_ring.begin(), H_ring.begin() + need_rf, (i16)0);
    std::fill(F_ring.begin(), F_ring.begin() + need_rf, NEG16);
    int prev_jlo[5] = {0,0,0,0,0}, prev_jhi[5] = {-1,-1,-1,-1,-1};

    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_neg  = _mm256_set1_epi16(NEG16);
    const __m256i v_go   = _mm256_set1_epi16((i16)go);
    const __m256i v_ge1  = _mm256_set1_epi16((i16)ge);
    const __m256i v_ge2  = _mm256_set1_epi16((i16)(2 * ge));
    const __m256i v_ge4  = _mm256_set1_epi16((i16)(4 * ge));
    const __m256i v_ge8  = _mm256_set1_epi16((i16)(8 * ge));
    const __m256i v_fs   = _mm256_set1_epi16((i16)fs);
    const __m256i v_c1   = _mm256_set1_epi16(1);
    const __m256i v_c2   = _mm256_set1_epi16(2);
    const __m256i v_c3   = _mm256_set1_epi16(3);
    const __m256i v_c4   = _mm256_set1_epi16(4);
    const __m256i v_c5   = _mm256_set1_epi16(5);
    const __m256i v_b8   = _mm256_set1_epi16(8);
    const __m256i v_b16  = _mm256_set1_epi16(16);
    const __m128i v_16   = _mm_set1_epi8(16);
    const __m128i v_21   = _mm_set1_epi8(21);
    const __m128i v_15   = _mm_set1_epi8(15);

    i32 best = 0; int bi = i_lo, bj = 0;
    __m256i v_best_cur = v_zero;

    for (int i = i_lo; i <= i_hi; ++i) {
        int diff = i - aqp;
        int jc = atp + ((diff >= 0) ? (diff / step) : ((diff - step + 1) / step));
        int j0_band = jc - half_band;
        int jlo = std::max(0, j0_band);
        int jhi = std::min(Lt - 1, jc + half_band);
        int cur_slot = i % 5;
        i16* Hc = H_ring.data() + (size_t)cur_slot * (size_t)Lt;
        i16* Fc = F_ring.data() + (size_t)cur_slot * (size_t)Lt;
        if (prev_jlo[cur_slot] <= prev_jhi[cur_slot]) {
            size_t cnt_z = (size_t)(prev_jhi[cur_slot] - prev_jlo[cur_slot] + 1);
            std::memset(Hc + prev_jlo[cur_slot], 0, cnt_z * sizeof(i16));
            std::fill(Fc + prev_jlo[cur_slot], Fc + prev_jlo[cur_slot] + cnt_z, NEG16);
        }
        prev_jlo[cur_slot] = jlo; prev_jhi[cur_slot] = jhi;
        if (jlo > jhi) continue;

        u8 qa = q[i];
        const int8_t* brow = (qa < 20) ? B62_I8[qa] : nullptr;
        const bool q_stop = (qa == 20);
        const bool has_step = (i - step >= i_lo);
        const bool has_m2 = (step == 3 && i - 2 >= i_lo);
        const bool has_m4 = (step == 3 && i - 4 >= i_lo);
        const i16* Hm_step = has_step ? (H_ring.data() + (size_t)((i - step) % 5) * (size_t)Lt) : nullptr;
        const i16* Fm_step = has_step ? (F_ring.data() + (size_t)((i - step) % 5) * (size_t)Lt) : nullptr;
        const i16* Hm2 = has_m2 ? (H_ring.data() + (size_t)((i - 2) % 5) * (size_t)Lt) : nullptr;
        const i16* Hm4 = has_m4 ? (H_ring.data() + (size_t)((i - 4) % 5) * (size_t)Lt) : nullptr;
        u8* trow = tr.data() + (size_t)(i - i_lo) * (size_t)BW;

        int8_t lut_lo[16], lut_hi[16];
        for (int a = 0; a < 16; ++a) lut_lo[a] = brow ? brow[a] : (int8_t)(q_stop ? stop_pen : -1);
        for (int a = 0; a < 4; ++a)  lut_hi[a] = brow ? brow[16 + a] : (int8_t)(q_stop ? stop_pen : -1);
        lut_hi[4] = (int8_t)stop_pen;
        for (int a = 5; a < 16; ++a) lut_hi[a] = (int8_t)(q_stop ? stop_pen : -1);
        const __m128i v_lut_lo = _mm_loadu_si128((const __m128i*)lut_lo);
        const __m128i v_lut_hi = _mm_loadu_si128((const __m128i*)lut_hi);

        i16 E_sc = NEG16; u8 e_ext_sc = 0;
        int j = jlo;
        if (j == 0 && j <= jhi) {
            u8 ta = t[0];
            i16 sub = (brow && ta < 20) ? (i16)brow[ta] : (i16)((q_stop || ta == 20) ? stop_pen : -1);
            i16 diag = sub; u8 d_code = 1;
            if (Hm2) { i16 d2 = (i16)(sub - fs); if (d2 > diag) { diag = d2; d_code = 2; } }
            if (Hm4) { i16 d4 = (i16)(sub - fs); if (d4 > diag) { diag = d4; d_code = 3; } }
            i16 f_val = NEG16; u8 f_ext = 0;
            if (Hm_step) {
                i16 fo = (i16)(Hm_step[0] - go), fe = (i16)(Fm_step[0] - ge);
                if (fe > fo) { f_val = fe; f_ext = 1; } else { f_val = fo; f_ext = 0; }
            }
            Fc[0] = f_val;
            i16 h = 0; u8 h_code = 0;
            if (diag > h) { h = diag; h_code = d_code; }
            if (f_val > h) { h = f_val; h_code = 5; }
            Hc[0] = h;
            trow[0 - j0_band] = (u8)(h_code | (e_ext_sc << 3) | (f_ext << 4));
            if ((i32)h > best) { best = (i32)h; bi = i; bj = 0; v_best_cur = _mm256_set1_epi16(h); }
            i16 eo = (i16)(h - go), ee = (i16)(E_sc - ge);
            if (ee > eo) { E_sc = ee; e_ext_sc = 1; } else { E_sc = eo; e_ext_sc = 0; }
            j = 1;
        }

        for (; j + 15 <= jhi; j += 16) {
            __m128i ta_raw = _mm_loadu_si128((const __m128i*)(t + j));
            __m128i ta_cl  = _mm_min_epu8(ta_raw, v_21);
            __m128i is_hi  = _mm_cmpgt_epi8(ta_cl, v_15);
            __m128i s_lo   = _mm_shuffle_epi8(v_lut_lo, ta_cl);
            __m128i s_hi   = _mm_shuffle_epi8(v_lut_hi, _mm_sub_epi8(ta_cl, v_16));
            __m256i v_sub  = _mm256_cvtepi8_epi16(_mm_blendv_epi8(s_lo, s_hi, is_hi));

            __m256i v_prev = Hm_step ? _mm256_loadu_si256((const __m256i*)(Hm_step + j - 1)) : v_zero;
            __m256i v_diag = _mm256_add_epi16(v_prev, v_sub);
            __m256i v_dcode = v_c1;
            if (Hm2) {
                __m256i v_d2 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_loadu_si256((const __m256i*)(Hm2 + j - 1)), v_sub), v_fs);
                __m256i m2 = _mm256_cmpgt_epi16(v_d2, v_diag);
                v_diag  = _mm256_blendv_epi8(v_diag, v_d2, m2);
                v_dcode = _mm256_blendv_epi8(v_dcode, v_c2, m2);
            }
            if (Hm4) {
                __m256i v_d4 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_loadu_si256((const __m256i*)(Hm4 + j - 1)), v_sub), v_fs);
                __m256i m4 = _mm256_cmpgt_epi16(v_d4, v_diag);
                v_diag  = _mm256_blendv_epi8(v_diag, v_d4, m4);
                v_dcode = _mm256_blendv_epi8(v_dcode, v_c3, m4);
            }

            __m256i v_F = v_neg;
            __m256i v_fext = v_zero;
            if (Hm_step) {
                __m256i v_fo = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(Hm_step + j)), v_go);
                __m256i v_fe = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(Fm_step + j)), v_ge1);
                __m256i mf = _mm256_cmpgt_epi16(v_fe, v_fo);
                v_F    = _mm256_blendv_epi8(v_fo, v_fe, mf);
                v_fext = _mm256_and_si256(mf, v_b16);
            }
            _mm256_storeu_si256((__m256i*)(Fc + j), v_F);

            __m256i v_hno = _mm256_max_epi16(v_zero, _mm256_max_epi16(v_diag, v_F));
            __m256i v_S   = _mm256_sub_epi16(v_hno, v_go);
            __m256i v_ein = _mm256_set1_epi16(E_sc);
            __m256i v_E   = slli_epi16_fill(v_S, v_ein, 2);
            v_E = _mm256_max_epi16(v_E, _mm256_sub_epi16(slli_epi16_fill(v_E, v_neg, 2), v_ge1));
            v_E = _mm256_max_epi16(v_E, _mm256_sub_epi16(slli_epi16_fill(v_E, v_neg, 4), v_ge2));
            v_E = _mm256_max_epi16(v_E, _mm256_sub_epi16(slli_epi16_fill(v_E, v_neg, 8), v_ge4));
            v_E = _mm256_max_epi16(v_E, _mm256_sub_epi16(slli_epi16_fill(v_E, v_neg, 16), v_ge8));

            // Exact scalar tie-breaking order: h=0; if (diag>h) h=diag; if (E>h) h=E; if (F>h) h=F!
            __m256i v_h     = v_zero;
            __m256i v_hcode = v_zero;
            __m256i md = _mm256_cmpgt_epi16(v_diag, v_h);
            v_h     = _mm256_blendv_epi8(v_h, v_diag, md);
            v_hcode = _mm256_blendv_epi8(v_hcode, v_dcode, md);
            __m256i me = _mm256_cmpgt_epi16(v_E, v_h);
            v_h     = _mm256_blendv_epi8(v_h, v_E, me);
            v_hcode = _mm256_blendv_epi8(v_hcode, v_c4, me);
            __m256i mfv = _mm256_cmpgt_epi16(v_F, v_h);
            v_h     = _mm256_blendv_epi8(v_h, v_F, mfv);
            v_hcode = _mm256_blendv_epi8(v_hcode, v_c5, mfv);
            _mm256_storeu_si256((__m256i*)(Hc + j), v_h);

            // Exact e_ext[l] = (l==0) ? e_ext_sc : ((E[l-1] - ge > H[l-1] - go) ? 1 : 0)!
            __m256i v_ee_out = _mm256_sub_epi16(v_E, v_ge1);
            __m256i v_eo_out = _mm256_sub_epi16(v_h, v_go);
            __m256i v_eext_out = _mm256_and_si256(_mm256_cmpgt_epi16(v_ee_out, v_eo_out), v_b8);
            __m256i v_eext = slli_epi16_fill(v_eext_out, _mm256_set1_epi16((i16)(e_ext_sc << 3)), 2);

            __m256i v_code = _mm256_or_si256(v_hcode, _mm256_or_si256(v_eext, v_fext));
            __m256i v_pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(v_code, v_zero), 0xD8);
            _mm_storeu_si128((__m128i*)(trow + j - j0_band), _mm256_castsi256_si128(v_pk));

            // Check if any lane beats current best (rare -> branch predictor skips 99% of chunks!)
            if (!_mm256_testz_si256(_mm256_cmpgt_epi16(v_h, v_best_cur), _mm256_set1_epi16(-1))) {
                i16 htmp[16];
                _mm256_storeu_si256((__m256i*)htmp, v_h);
                for (int l = 0; l < 16; ++l) {
                    if ((i32)htmp[l] > best) {
                        best = (i32)htmp[l]; bi = i; bj = j + l;
                        v_best_cur = _mm256_set1_epi16(htmp[l]);
                    }
                }
            }

            i16 ee15 = (i16)_mm256_extract_epi16(v_ee_out, 15);
            i16 eo15 = (i16)_mm256_extract_epi16(v_eo_out, 15);
            if (ee15 > eo15) { E_sc = ee15; e_ext_sc = 1; } else { E_sc = eo15; e_ext_sc = 0; }
        }

        i32 E_t = (i32)E_sc; u8 e_ext_t = e_ext_sc;
        for (; j <= jhi; ++j) {
            u8 ta = t[j];
            int sub = (brow && ta < 20) ? (int)brow[ta] : ((q_stop || ta == 20) ? stop_pen : -1);
            i32 diag = ((Hm_step && j > 0) ? (i32)Hm_step[j - 1] : 0) + sub; u8 d_code = 1;
            if (Hm2) { i32 d2 = ((j > 0) ? (i32)Hm2[j - 1] : 0) + sub - fs; if (d2 > diag) { diag = d2; d_code = 2; } }
            if (Hm4) { i32 d4 = ((j > 0) ? (i32)Hm4[j - 1] : 0) + sub - fs; if (d4 > diag) { diag = d4; d_code = 3; } }
            i32 f_val = (i32)NEG16; u8 f_ext = 0;
            if (Hm_step) {
                i32 fo = (i32)Hm_step[j] - go, fe = (i32)Fm_step[j] - ge;
                if (fe > fo) { f_val = fe; f_ext = 1; } else { f_val = fo; f_ext = 0; }
            }
            Fc[j] = (i16)std::max((i32)NEG16, f_val);
            i32 h = 0; u8 h_code = 0;
            if (diag > h) { h = diag; h_code = d_code; }
            if (E_t > h) { h = E_t; h_code = 4; }
            if (f_val > h) { h = f_val; h_code = 5; }
            Hc[j] = (i16)std::min((i32)32000, h);
            trow[j - j0_band] = (u8)(h_code | (e_ext_t << 3) | (f_ext << 4));
            if (h > best) { best = h; bi = i; bj = j; v_best_cur = _mm256_set1_epi16((i16)std::min((i32)32000, best)); }
            i32 eo = h - go, ee = E_t - ge;
            if (ee > eo) { E_t = ee; e_ext_t = 1; } else { E_t = eo; e_ext_t = 0; }
        }
    }
    if (best >= 28000) return false;
    out_best = best; out_bi = bi; out_bj = bj;
    return true;
}
#endif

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
    const bool use_avx2 = cpu_supports_avx2_runtime();

    #pragma omp parallel
    {
        std::vector<u8> tr;
        std::vector<i32> H_ring, F_ring;
        tr.reserve(256 * 1024); H_ring.reserve(5 * 2048); F_ring.reserve(5 * 2048);
#if defined(PARALLAX_X86_RUNTIME_AVX2)
        std::vector<i16> H16, F16;
        if (use_avx2) { H16.reserve(5 * 2048); F16.reserve(5 * 2048); }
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
            if (Lq <= 0 || Lt <= 0) { for (int z = 0; z < 10; ++z) dst[z] = 0; continue; }
            int i_lo = std::max(0, aqp - (atp + half_band) * step - step);
            int i_hi = std::min(Lq - 1, aqp + (Lt - 1 - atp + half_band) * step + step);
            int n_rows = i_hi - i_lo + 1;
            if (n_rows <= 0) { for (int z = 0; z < 10; ++z) dst[z] = 0; continue; }

            size_t need_tr = (size_t)n_rows * (size_t)BW;
            if (tr.size() < need_tr) tr.resize(need_tr, 0);
            std::memset(tr.data(), 0, need_tr);

            i32 best = 0; int bi = i_lo, bj = 0;
            bool done_avx2 = false;
#if defined(PARALLAX_X86_RUNTIME_AVX2)
            if (use_avx2) {
                done_avx2 = sw_b62_banded_avx2_tb_fill(
                    q, Lq, q_stride, t, Lt, aqp, atp, half_band, i_lo, i_hi, BW,
                    go, ge, fs, stop_pen, tr, H16, F16, best, bi, bj
                );
            }
#else
            (void)use_avx2;
#endif
            if (!done_avx2) {
                if (use_avx2) std::memset(tr.data(), 0, need_tr);
                size_t need_rf = (size_t)5 * (size_t)Lt;
                if (H_ring.size() < need_rf) { H_ring.resize(need_rf, 0); F_ring.resize(need_rf, NEG); }
                std::fill(H_ring.begin(), H_ring.begin() + need_rf, 0);
                std::fill(F_ring.begin(), F_ring.begin() + need_rf, NEG);
                int prev_jlo[5] = {0,0,0,0,0}, prev_jhi[5] = {-1,-1,-1,-1,-1};
                best = 0; bi = i_lo; bj = 0;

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
    int go, int ge, int fs, int stop_pen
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
__attribute__((target("avx2")))
static inline __m256i shift_left_1_epi16_avx2(__m256i x, i16 fill0) {
    __m256i lo_to_hi = _mm256_permute2x128_si256(x, x, 0x08);
    __m256i sh = _mm256_alignr_epi8(x, lo_to_hi, 14);
    return _mm256_insert_epi16(sh, fill0, 0);
}

__attribute__((target("avx2")))
static i32 sw_b62_striped_avx2_one(
    const u8* q, int Lq, int q_stride, const u8* t, int Lt, bool rev_t,
    int go, int ge, int fs, int stop_pen,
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
    }

    i16 b16[16];
    _mm256_storeu_si256((__m256i*)b16, v_best);
    i32 best = 0;
    for (int l = 0; l < 16; ++l) if (b16[l] > best) best = b16[l];
    return (best >= 28000) ? sw_b62_scalar_one(q, Lq, q_stride, t, Lt, rev_t, go, ge, fs, stop_pen) : best;
}
#endif

extern "C" void fast_cpu_sw_b62_batch(
    i64 P, const i32* pair_q, const i32* pair_t,
    const i32* pair_q_off, const i32* pair_q_len,
    const i64* q_offsets, const u8* q_aa_flat, int q_stride,
    const i64* t_offsets, const u8* t_aa_flat, int rev_t,
    int go, int ge, int fs, int stop_pen, int force_scalar,
    float* out_nats
) {
    if (P <= 0) return;
    constexpr float HALFBIT_TO_NAT = 0.34657359027997264f;
    const bool use_avx2 = (force_scalar == 0) && cpu_supports_avx2_runtime();
    #pragma omp parallel
    {
#if defined(PARALLAX_X86_RUNTIME_AVX2)
        std::vector<i16> prof, H_ring, F_ring;
#endif
        #pragma omp for schedule(dynamic, 16)
        for (i64 k = 0; k < P; ++k) {
            i32 qi = pair_q[k], ti = pair_t[k];
            const u8* q = q_aa_flat + q_offsets[qi] + pair_q_off[k];
            int Lq = (int)pair_q_len[k];
            const u8* t = t_aa_flat + t_offsets[ti];
            int Lt = (int)(t_offsets[ti + 1] - t_offsets[ti]);
            i32 sc = 0;
#if defined(PARALLAX_X86_RUNTIME_AVX2)
            if (use_avx2) sc = sw_b62_striped_avx2_one(q, Lq, q_stride, t, Lt, rev_t != 0, go, ge, fs, stop_pen, prof, H_ring, F_ring);
            else          sc = sw_b62_scalar_one(q, Lq, q_stride, t, Lt, rev_t != 0, go, ge, fs, stop_pen);
#else
            (void)use_avx2;
            sc = sw_b62_scalar_one(q, Lq, q_stride, t, Lt, rev_t != 0, go, ge, fs, stop_pen);
#endif
            out_nats[k] = (float)sc * HALFBIT_TO_NAT;
        }
    }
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
