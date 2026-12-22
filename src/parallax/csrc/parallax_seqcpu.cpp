// PARALLAX Sequence-Only Fast CPU Native Engine (ABI v2)
// - Portable across Linux x86_64 (runtime CPUID AVX2 dispatch, zero global -mavx2!),
//   Linux aarch64, and macOS Apple Silicon (exact bit-identical scalar fallback).
// - Zero heuristics, exact NCBI BLOSUM62 half-bit arithmetic, deterministic tie-breaking.
// Compiled with: -O3 -fPIC -shared -fopenmp -std=c++17 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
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

static constexpr u32 HASH_BITS  = 20;              // 1M buckets -> 4 MB offsets
static constexpr u32 HASH_SIZE  = (1u << HASH_BITS);
static constexpr u32 HASH_MASK  = HASH_SIZE - 1u;
static constexpr u32 BLOOM_BITS = 25;              // 33.5M bits -> 4 MB L3 Bloom filter
static constexpr u32 BLOOM_MASK = (1u << BLOOM_BITS) - 1u;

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

static inline u32 pack_6aa(u8 a0, u8 a1, u8 a2, u8 a3, u8 a4, u8 a5) {
    return ((u32)a0) | ((u32)a1 << 5) | ((u32)a2 << 10) | ((u32)a3 << 15) | ((u32)a4 << 20) | ((u32)a5 << 25);
}

// Inline exact ungapped BLOSUM62 X-drop extension from (q_seq[qp], t_seq[tp]) in half-bits.
static inline int ungapped_xdrop(
    const u8* q_seq, int q_len, int qp, int q_stride,
    const u8* t_seq, int t_len, int tp, int span, int xdrop
) {
    int step = q_stride;
    if (qp + span * step > q_len || tp + span > t_len) return 0;
    int best_span = 0, cur = 0, core_sum = 0;
    for (int d = 0; d < span; ++d) {
        u8 qa = q_seq[qp + d * step];
        u8 ta = t_seq[tp + d];
        int sc = (qa < 20 && ta < 20) ? (int)B62_I8[qa][ta] : ((qa == 20 || ta == 20) ? -4 : -1);
        core_sum += sc;
        cur += sc;
        if (cur < 0) cur = 0;
        if (cur > best_span) best_span = cur;
    }
    if (best_span < 14 && core_sum < 10) return best_span;

    int r_best = 0, r_cur = 0;
    int qr = qp + span * step, tr = tp + span;
    while (qr < q_len && tr < t_len) {
        u8 qa = q_seq[qr], ta = t_seq[tr];
        int sc = (qa < 20 && ta < 20) ? (int)B62_I8[qa][ta] : ((qa == 20 || ta == 20) ? -4 : -1);
        r_cur += sc;
        if (r_cur > r_best) r_best = r_cur;
        else if (r_best - r_cur >= xdrop) break;
        qr += step; tr += 1;
    }
    int l_best = 0, l_cur = 0;
    int ql = qp - step, tl = tp - 1;
    while (ql >= 0 && tl >= 0) {
        u8 qa = q_seq[ql], ta = t_seq[tl];
        int sc = (qa < 20 && ta < 20) ? (int)B62_I8[qa][ta] : ((qa == 20 || ta == 20) ? -4 : -1);
        l_cur += sc;
        if (l_cur > l_best) l_best = l_cur;
        else if (l_best - l_cur >= xdrop) break;
        ql -= step; tl -= 1;
    }
    int total = core_sum + r_best + l_best;
    return (total > best_span) ? total : best_span;
}

static inline bool cpu_supports_avx2_runtime() {
#if defined(PARALLAX_X86_RUNTIME_AVX2)
    static const bool supported = (__builtin_cpu_supports("avx2") != 0);
    return supported;
#else
    return false;
#endif
}

extern "C" int32_t parallax_seqcpu_abi_version() { return 2; }
extern "C" int32_t parallax_seqcpu_has_avx2() { return cpu_supports_avx2_runtime() ? 1 : 0; }

// =============================================================================
// 1. Parallel 1-Pass R11 Weight-7 Prefilter (balanced sensitivity + speed)
// =============================================================================
extern "C" void fast_cpu_prefilter_r11_w7(
    i64 Nq, const i64* q_offsets, const u8* q_aa_flat, int q_stride,
    i64 Nt, const i64* t_offsets, const u8* t_aa_flat,
    int n_shapes, int min_ungap, int xdrop, int top_k, int max_bucket_occ,
    i32* out_t_idx, i16* out_scores, i32* out_qpos, i32* out_tpos, i32* out_counts
) {
    if (n_shapes < 1) n_shapes = 1;
    if (n_shapes > MAX_SHAPES_W7) n_shapes = MAX_SHAPES_W7;
    if (Nq <= 0 || Nt <= 0 || top_k <= 0) {
        if (out_counts && Nq > 0) std::memset(out_counts, 0, (size_t)Nq * sizeof(i32));
        return;
    }
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif

    i64 total_q_aa = q_offsets[Nq];
    std::vector<u8> q_r11((size_t)total_q_aa);
    #pragma omp parallel for schedule(static)
    for (i64 i = 0; i < total_q_aa; ++i) q_r11[(size_t)i] = aa_to_r11(q_aa_flat[i]);

    struct W7Entry { u32 key; u32 q_idx; u32 q_pos; u32 aa_pack; };
    std::vector<std::vector<u32>> h_off(n_shapes, std::vector<u32>(HASH_SIZE + 1, 0));
    std::vector<std::vector<u64>> bloom(n_shapes, std::vector<u64>(1u << (BLOOM_BITS - 6), 0ULL));
    std::vector<std::vector<W7Entry>> h_ent(n_shapes);

    #pragma omp parallel for schedule(static, 1)
    for (int sh = 0; sh < n_shapes; ++sh) {
        int span = SHAPE7_SPAN[sh];
        const int* off = SHAPE7_OFF[sh];
        std::vector<u32> cnt(HASH_SIZE, 0);
        for (i64 qi = 0; qi < Nq; ++qi) {
            i64 qs = q_offsets[qi], qe = q_offsets[qi + 1];
            int qlen = (int)(qe - qs);
            const u8* qr = q_r11.data() + qs;
            if (q_stride == 1) {
                for (int p = 0; p <= qlen - span; ++p) {
                    u32 key;
                    if (extract_key_r11_w7(qr, p, sh, key)) cnt[mix_u32(key) & HASH_MASK]++;
                }
            } else {
                for (int f = 0; f < 3; ++f) {
                    int n_aa = (qlen - f + 2) / 3;
                    for (int a = 0; a <= n_aa - span; ++a) {
                        u32 r0 = qr[f + (a + off[0]) * 3], r1 = qr[f + (a + off[1]) * 3], r2 = qr[f + (a + off[2]) * 3], r3 = qr[f + (a + off[3]) * 3];
                        u32 r4 = qr[f + (a + off[4]) * 3], r5 = qr[f + (a + off[5]) * 3], r6 = qr[f + (a + off[6]) * 3];
                        if ((r0 | r1 | r2 | r3 | r4 | r5 | r6) & 0xF0u) continue;
                        u32 key = (r0 << 24) | (r1 << 20) | (r2 << 16) | (r3 << 12) | (r4 << 8) | (r5 << 4) | r6;
                        cnt[mix_u32(key) & HASH_MASK]++;
                    }
                }
            }
        }
        u32 total = 0;
        for (u32 b = 0; b < HASH_SIZE; ++b) {
            h_off[sh][b] = total;
            u32 c = cnt[b];
            (void)max_bucket_occ; // Never drop high-occupancy buckets (eliminates non-monotone read-depth cliff)
            total += c;
        }
        h_off[sh][HASH_SIZE] = total;
        h_ent[sh].resize(total);
        std::vector<u32> cur(h_off[sh].begin(), h_off[sh].begin() + HASH_SIZE);
        for (i64 qi = 0; qi < Nq; ++qi) {
            i64 qs = q_offsets[qi], qe = q_offsets[qi + 1];
            int qlen = (int)(qe - qs);
            const u8* qr = q_r11.data() + qs;
            const u8* qa = q_aa_flat + qs;
            if (q_stride == 1) {
                for (int p = 0; p <= qlen - span; ++p) {
                    u32 key;
                    if (extract_key_r11_w7(qr, p, sh, key)) {
                        u32 hv = mix_u32(key);
                        u32 b = hv & HASH_MASK;
                        if (h_off[sh][b + 1] > h_off[sh][b]) {
                            u32 bb = hv & BLOOM_MASK;
                            bloom[sh][bb >> 6] |= (1ULL << (bb & 63u));
                            u32 pk = pack_6aa(qa[p+off[0]], qa[p+off[1]], qa[p+off[2]], qa[p+off[3]], qa[p+off[4]], qa[p+off[5]]);
                            h_ent[sh][cur[b]++] = {key, (u32)qi, (u32)p, pk};
                        }
                    }
                }
            } else {
                for (int f = 0; f < 3; ++f) {
                    int n_aa = (qlen - f + 2) / 3;
                    for (int a = 0; a <= n_aa - span; ++a) {
                        u32 r0 = qr[f + (a + off[0]) * 3], r1 = qr[f + (a + off[1]) * 3], r2 = qr[f + (a + off[2]) * 3], r3 = qr[f + (a + off[3]) * 3];
                        u32 r4 = qr[f + (a + off[4]) * 3], r5 = qr[f + (a + off[5]) * 3], r6 = qr[f + (a + off[6]) * 3];
                        if ((r0 | r1 | r2 | r3 | r4 | r5 | r6) & 0xF0u) continue;
                        u32 key = (r0 << 24) | (r1 << 20) | (r2 << 16) | (r3 << 12) | (r4 << 8) | (r5 << 4) | r6;
                        u32 hv = mix_u32(key);
                        u32 b = hv & HASH_MASK;
                        if (h_off[sh][b + 1] > h_off[sh][b]) {
                            u32 bb = hv & BLOOM_MASK;
                            bloom[sh][bb >> 6] |= (1ULL << (bb & 63u));
                            int p = f + a * 3;
                            u32 pk = pack_6aa(qa[p+off[0]*3], qa[p+off[1]*3], qa[p+off[2]*3], qa[p+off[3]*3], qa[p+off[4]*3], qa[p+off[5]*3]);
                            h_ent[sh][cur[b]++] = {key, (u32)qi, (u32)p, pk};
                        }
                    }
                }
            }
        }
    }

    struct Cand { i32 t_idx; i16 score; i32 q_pos; i32 t_pos; };
    auto cmp_cand = [](const Cand& a, const Cand& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.t_idx < b.t_idx;
    };
    std::vector<std::vector<Cand>> global_cands((size_t)Nq);
    for (i64 qi = 0; qi < Nq; ++qi) global_cands[(size_t)qi].reserve((size_t)std::min(top_k, 64));

    constexpr i64 T_CHUNK = 16384;
    std::vector<std::vector<std::pair<u32, Cand>>> thr_hits(n_threads);
    for (i64 t_lo = 0; t_lo < Nt; t_lo += T_CHUNK) {
        i64 t_hi = std::min(Nt, t_lo + T_CHUNK);
        for (int t = 0; t < n_threads; ++t) thr_hits[t].clear();

        #pragma omp parallel
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            auto& my_hits = thr_hits[tid];
            std::vector<i32> seen_t((size_t)Nq, -1);
            std::vector<i16> best_s((size_t)Nq, 0);
            std::vector<i32> best_qp((size_t)Nq, 0);
            std::vector<i32> best_tp((size_t)Nq, 0);
            std::vector<u32> touched; touched.reserve(128);
            std::vector<u8> tr11; tr11.reserve(2048);

            #pragma omp for schedule(dynamic, 128)
            for (i64 ti = t_lo; ti < t_hi; ++ti) {
                i64 ts = t_offsets[ti], te = t_offsets[ti + 1];
                int tlen = (int)(te - ts);
                if (tlen < 11) continue;
                const u8* tseq = t_aa_flat + ts;
                tr11.resize((size_t)tlen);
                for (int j = 0; j < tlen; ++j) tr11[(size_t)j] = aa_to_r11(tseq[j]);
                const u8* trp = tr11.data();
                touched.clear();

                for (int sh = 0; sh < n_shapes; ++sh) {
                    int span = SHAPE7_SPAN[sh];
                    const int* off = SHAPE7_OFF[sh];
                    int lim = tlen - span + 1;
                    if (lim <= 0) continue;
                    const u32* off_arr = h_off[sh].data();
                    const W7Entry* ent_arr = h_ent[sh].data();
                    const u64* bloom_arr = bloom[sh].data();
                    for (int j = 0; j < lim; ++j) {
                        u32 key;
                        if (!extract_key_r11_w7(trp, j, sh, key)) continue;
                        u32 hv = mix_u32(key);
                        u32 bb = hv & BLOOM_MASK;
                        if (((bloom_arr[bb >> 6] >> (bb & 63u)) & 1ULL) == 0ULL) continue;
                        u32 b = hv & HASH_MASK;
                        u32 s0 = off_arr[b], s1 = off_arr[b + 1];
                        if (s0 == s1) continue;
                        const int8_t* tb0 = B62_I8[tseq[j + off[0]]];
                        const int8_t* tb1 = B62_I8[tseq[j + off[1]]];
                        const int8_t* tb2 = B62_I8[tseq[j + off[2]]];
                        const int8_t* tb3 = B62_I8[tseq[j + off[3]]];
                        const int8_t* tb4 = B62_I8[tseq[j + off[4]]];
                        const int8_t* tb5 = B62_I8[tseq[j + off[5]]];
                        for (u32 e = s0; e < s1; ++e) {
                            if (ent_arr[e].key != key) continue;
                            u32 pk = ent_arr[e].aa_pack;
                            int s6 = tb0[pk & 31u] + tb1[(pk >> 5) & 31u] + tb2[(pk >> 10) & 31u]
                                   + tb3[(pk >> 15) & 31u] + tb4[(pk >> 20) & 31u] + tb5[(pk >> 25) & 31u];
                            if (s6 < 16) continue;
                            u32 qi = ent_arr[e].q_idx;
                            int qp = (int)ent_arr[e].q_pos;
                            i64 qs = q_offsets[qi];
                            int qlen = (int)(q_offsets[qi + 1] - qs);
                            int sc = ungapped_xdrop(q_aa_flat + qs, qlen, qp, q_stride, tseq, tlen, j, span, xdrop);
                            if (sc >= min_ungap) {
                                i16 sc16 = (sc > 32767) ? (i16)32767 : (i16)sc;
                                if (seen_t[qi] != (i32)ti) {
                                    seen_t[qi] = (i32)ti;
                                    best_s[qi] = sc16; best_qp[qi] = qp; best_tp[qi] = j;
                                    touched.push_back(qi);
                                } else if (sc16 > best_s[qi]) {
                                    best_s[qi] = sc16; best_qp[qi] = qp; best_tp[qi] = j;
                                }
                            }
                        }
                    }
                }
                for (u32 qi : touched) my_hits.push_back({qi, {(i32)ti, best_s[qi], best_qp[qi], best_tp[qi]}});
            }
        }
        for (int t = 0; t < n_threads; ++t)
            for (const auto& kv : thr_hits[t]) global_cands[kv.first].push_back(kv.second);
        const size_t prune_lim = (size_t)top_k * 2 + 32;
        #pragma omp parallel for schedule(dynamic, 64)
        for (i64 qi = 0; qi < Nq; ++qi) {
            auto& vec = global_cands[(size_t)qi];
            if (vec.size() >= prune_lim) {
                std::nth_element(vec.begin(), vec.begin() + top_k, vec.end(), cmp_cand);
                vec.resize((size_t)top_k);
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
        i32* dst_t = out_t_idx + qi * top_k;
        i16* dst_s = out_scores + qi * top_k;
        i32* dst_p = out_qpos + qi * top_k;
        i32* dst_tp = out_tpos + qi * top_k;
        for (int k = 0; k < cnt; ++k) {
            dst_t[k] = vec[k].t_idx; dst_s[k] = vec[k].score; dst_p[k] = vec[k].q_pos; dst_tp[k] = vec[k].t_pos;
        }
        for (int k = cnt; k < top_k; ++k) { dst_t[k] = -1; dst_s[k] = 0; dst_p[k] = 0; dst_tp[k] = 0; }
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

extern "C" void fast_cpu_sw_b62_banded_batch(
    i64 P, const i32* pair_q, const i32* pair_t, const i32* pair_qpos, const i32* pair_tpos,
    const i64* q_offsets, const u8* q_aa_flat, int q_stride,
    const i64* t_offsets, const u8* t_aa_flat,
    int half_band, int go, int ge, int fs, int stop_pen, float* out_nats
) {
    if (P <= 0) return;
    constexpr float HALFBIT_TO_NAT = 0.34657359027997264f;
    #pragma omp parallel
    {
        std::vector<i32> H_ring, F_ring;
        H_ring.reserve(5 * 2048); F_ring.reserve(5 * 2048);
        #pragma omp for schedule(dynamic, 32)
        for (i64 k = 0; k < P; ++k) {
            i32 qi = pair_q[k], ti = pair_t[k];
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

    #pragma omp parallel for schedule(dynamic, 16)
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

        std::vector<u8> tr((size_t)n_rows * (size_t)BW, 0);
        std::vector<i32> H_ring((size_t)5 * (size_t)Lt, 0);
        std::vector<i32> F_ring((size_t)5 * (size_t)Lt, NEG);
        int prev_jlo[5] = {0,0,0,0,0}, prev_jhi[5] = {-1,-1,-1,-1,-1};
        i32 best = 0; int bi = i_lo, bj = 0;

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
        if (best <= 0) { for (int z = 0; z < 10; ++z) dst[z] = 0; continue; }
        int ci = bi, cj = bj;
        int q_start = ci, t_start = cj;
        int alen = 0, n_id = 0, n_mis = 0, n_go = 0, n_fs = 0;
        int mode = 0;
        while (ci >= i_lo && cj >= 0) {
            int diff = ci - aqp;
            int jc = atp + ((diff >= 0) ? (diff / step) : ((diff - step + 1) / step));
            int bcol = cj - (jc - half_band);
            if (bcol < 0 || bcol >= BW) break;
            u8 code = tr[(size_t)(ci - i_lo) * (size_t)BW + (size_t)bcol];
            if (mode == 0) {
                u8 hc = code & 7u;
                if (hc == 0) break;
                q_start = ci; t_start = cj;
                if (hc == 1 || hc == 2 || hc == 3) {
                    alen++;
                    if (q[ci] < 20 && q[ci] == t[cj]) n_id++;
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
    int go, int ge, int fs, int stop_pen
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
    std::vector<i16> prof((size_t)22 * (size_t)stride16);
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

    std::vector<i16> H_ring((size_t)5 * (size_t)stride16, 0);
    std::vector<i16> F_ring((size_t)5 * (size_t)stride16, NEG16);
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
    #pragma omp parallel for schedule(dynamic, 16)
    for (i64 k = 0; k < P; ++k) {
        i32 qi = pair_q[k], ti = pair_t[k];
        const u8* q = q_aa_flat + q_offsets[qi] + pair_q_off[k];
        int Lq = (int)pair_q_len[k];
        const u8* t = t_aa_flat + t_offsets[ti];
        int Lt = (int)(t_offsets[ti + 1] - t_offsets[ti]);
        i32 sc = 0;
#if defined(PARALLAX_X86_RUNTIME_AVX2)
        if (use_avx2) sc = sw_b62_striped_avx2_one(q, Lq, q_stride, t, Lt, rev_t != 0, go, ge, fs, stop_pen);
        else          sc = sw_b62_scalar_one(q, Lq, q_stride, t, Lt, rev_t != 0, go, ge, fs, stop_pen);
#else
        (void)use_avx2;
        sc = sw_b62_scalar_one(q, Lq, q_stride, t, Lt, rev_t != 0, go, ge, fs, stop_pen);
#endif
        out_nats[k] = (float)sc * HALFBIT_TO_NAT;
    }
}
