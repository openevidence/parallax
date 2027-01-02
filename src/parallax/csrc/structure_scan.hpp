// Structure search: exhaustive coarse scan, product-quantized tokens, inter-sequence SIMD local alignment.
#pragma once
#include "structure_descriptor.hpp"

namespace s3 {

constexpr int PM = 8;    // subspaces
constexpr int PK = 16;   // centroids per subspace
constexpr int LN = 32;   // targets per block
constexpr int PD = ND / PM;

struct Codebook {
  float c[PM][PK][PD];   // centroid in subspace m (dims m, m+PM, ...)
};

inline int pq_assign(const Codebook& cb, int m, const float* z) {
  int b = 0; float bd = 1e30f;
  for (int k = 0; k < PK; ++k) { float d = 0; for (int t = 0; t < PD; ++t) d += sq(z[m + t * PM] - cb.c[m][k][t]); if (d < bd) { bd = d; b = k; } }
  return b;
}

// Blocks of LN targets. codes[((base[b] + j) * PM + m) * LN + lane].
struct ScanIndex {
  int n = 0;
  std::vector<i32> order;      // slot -> target
  std::vector<i32> blen;       // tokens per block
  std::vector<i64> base;       // in token rows
  std::vector<u8> codes;       // one code per byte
  std::vector<i32> len;
  // tok holds PM codes per token, concatenated; off[i] is the first token of target i.
  void build(const std::vector<u8>& tok, const std::vector<i64>& off) {
    n = (int)off.size() - 1; order.resize(n); std::iota(order.begin(), order.end(), 0);
    len.resize(n); for (int i = 0; i < n; ++i) len[i] = (int)(off[i + 1] - off[i]);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return len[a] < len[b]; });
    int nb = (n + LN - 1) / LN; blen.assign(nb, 0); base.assign(nb + 1, 0);
    for (int b = 0; b < nb; ++b) { blen[b] = len[order[std::min(n, (b + 1) * LN) - 1]]; base[b + 1] = base[b] + blen[b]; }
    codes.assign((size_t)base[nb] * PM * LN, 0);
    for (int s = 0; s < n; ++s) {
      int b = s / LN, l = s % LN;
      for (int j = 0; j < len[order[s]]; ++j) for (int m = 0; m < PM; ++m) codes[((size_t)(base[b] + j) * PM + m) * LN + l] = tok[(size_t)(off[order[s]] + j) * PM + m];
    }
  }
};

struct ScanWork { std::vector<i16> H; };

constexpr int SBLK = 4;        // residues per scan token
constexpr float SSCALE = 24.f; // integer units per nat
constexpr int SLIM = 31;       // bound on one table entry, so that four of them sum within a signed byte
constexpr int SGAP = 12;       // linear gap cost (0.5 nat)
constexpr int SCAP = 30000;    // saturation level shared by every instruction set

// Local alignment with a linear gap cost of one query against LN targets. lut: [nq][PM][PK].
// Portable reference.
inline void scan_block_ref(const ScanIndex& I, int b, const i8* lut, int nq, ScanWork& W, i16* out) {
  int n = I.blen[b], full = n; i16 lim[LN];
  for (int l = 0; l < LN; ++l) { int q = b * LN + l; lim[l] = (i16)std::min(32000, q < I.n ? I.len[I.order[q]] : 0); full = std::min<int>(full, lim[l]); }
  W.H.assign((size_t)(n + 1) * LN, 0); i16* H = W.H.data();
  const u8* C = I.codes.data() + (size_t)I.base[b] * PM * LN;
  int best[LN] = {0};
  for (int i = 0; i < nq; ++i) {
    int d[LN] = {0}, l[LN] = {0}; const i8* t = lut + (size_t)i * PM * PK;
    for (int j = 0; j < n; ++j) {
      const u8* c = C + (size_t)j * PM * LN;
      for (int k = 0; k < LN; ++k) {
        int s = 0; for (int m = 0; m < PM; ++m) s += t[m * PK + c[m * LN + k]];
        int u = H[(size_t)j * LN + k];
        int h = std::min(std::max(std::max(d[k] + s, 0), std::max(u, l[k]) - SGAP), SCAP);
        H[(size_t)j * LN + k] = (i16)h;
        if (j >= full && !(lim[k] > std::min(j, 32000))) h = 0;
        best[k] = std::max(best[k], h); d[k] = u; l[k] = h;
      }
    }
  }
  for (int k = 0; k < LN; ++k) out[k] = (i16)best[k];
}

// The same recurrence with AVX-512BW and AVX2. All three return identical integers.
#if S3_X86
__attribute__((target("avx512f,avx512bw"))) inline void scan_block_avx512(const ScanIndex& I, int b, const i8* lut, int nq, ScanWork& W, i16* out) {
  int n = I.blen[b], full = n;
  alignas(64) i16 lim[LN];
  for (int l = 0; l < LN; ++l) { int q = b * LN + l; lim[l] = (i16)std::min(32000, q < I.n ? I.len[I.order[q]] : 0); full = std::min<int>(full, lim[l]); }
  W.H.assign((size_t)(n + 1) * LN, 0); i16* H = W.H.data();
  const u8* C = I.codes.data() + (size_t)I.base[b] * PM * LN;
  __m512i zero = _mm512_setzero_si512(), g = _mm512_set1_epi16(SGAP), cap = _mm512_set1_epi16(SCAP), best = zero, vlim = _mm512_load_si512(lim);
  __m256i T[PM];
  for (int i = 0; i < nq; ++i) {
    for (int m = 0; m < PM; ++m) T[m] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(lut + ((size_t)i * PM + m) * PK)));
    __m512i d = zero, l = zero;
    for (int j = 0; j < n; ++j) {
      const u8* c = C + (size_t)j * PM * LN; __m512i s = zero;
      for (int q = 0; q < PM; q += 4) {
        __m256i a = _mm256_shuffle_epi8(T[q], _mm256_loadu_si256((const __m256i*)(c + q * LN)));
        for (int m = q + 1; m < q + 4; ++m) a = _mm256_add_epi8(a, _mm256_shuffle_epi8(T[m], _mm256_loadu_si256((const __m256i*)(c + m * LN))));
        s = _mm512_add_epi16(s, _mm512_cvtepi8_epi16(a));
      }
      __m512i u = _mm512_loadu_si512(H + (size_t)j * LN);
      __m512i h = _mm512_min_epi16(_mm512_max_epi16(_mm512_max_epi16(_mm512_add_epi16(d, s), zero), _mm512_sub_epi16(_mm512_max_epi16(u, l), g)), cap);
      _mm512_storeu_si512(H + (size_t)j * LN, h);
      if (j >= full) h = _mm512_maskz_mov_epi16(_mm512_cmpgt_epi16_mask(vlim, _mm512_set1_epi16((short)std::min(j, 32000))), h);
      best = _mm512_max_epi16(best, h); d = u; l = h;
    }
  }
  _mm512_storeu_si512(out, best);
}
__attribute__((target("avx2"))) inline void scan_block_avx2(const ScanIndex& I, int b, const i8* lut, int nq, ScanWork& W, i16* out) {
  int n = I.blen[b], full = n;
  alignas(64) i16 lim[LN];
  for (int l = 0; l < LN; ++l) { int q = b * LN + l; lim[l] = (i16)std::min(32000, q < I.n ? I.len[I.order[q]] : 0); full = std::min<int>(full, lim[l]); }
  W.H.assign((size_t)(n + 1) * LN, 0); i16* H = W.H.data();
  const u8* C = I.codes.data() + (size_t)I.base[b] * PM * LN;
  __m256i zero = _mm256_setzero_si256(), g = _mm256_set1_epi16(SGAP), cap = _mm256_set1_epi16(SCAP), b0 = zero, b1 = zero;
  __m256i m0 = _mm256_load_si256((const __m256i*)lim), m1 = _mm256_load_si256((const __m256i*)(lim + 16));
  __m256i T[PM];
  for (int i = 0; i < nq; ++i) {
    for (int m = 0; m < PM; ++m) T[m] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(lut + ((size_t)i * PM + m) * PK)));
    __m256i d0 = zero, l0 = zero, d1 = zero, l1 = zero;
    for (int j = 0; j < n; ++j) {
      const u8* c = C + (size_t)j * PM * LN; __m256i s0 = zero, s1 = zero;
      for (int q = 0; q < PM; q += 4) {
        __m256i a = _mm256_shuffle_epi8(T[q], _mm256_loadu_si256((const __m256i*)(c + q * LN)));
        for (int m = q + 1; m < q + 4; ++m) a = _mm256_add_epi8(a, _mm256_shuffle_epi8(T[m], _mm256_loadu_si256((const __m256i*)(c + m * LN))));
        s0 = _mm256_add_epi16(s0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a)));
        s1 = _mm256_add_epi16(s1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(a, 1)));
      }
      __m256i* hp = (__m256i*)(H + (size_t)j * LN);
      __m256i u0 = _mm256_loadu_si256(hp), u1 = _mm256_loadu_si256(hp + 1);
      __m256i h0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_max_epi16(_mm256_add_epi16(d0, s0), zero), _mm256_sub_epi16(_mm256_max_epi16(u0, l0), g)), cap);
      __m256i h1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_max_epi16(_mm256_add_epi16(d1, s1), zero), _mm256_sub_epi16(_mm256_max_epi16(u1, l1), g)), cap);
      _mm256_storeu_si256(hp, h0); _mm256_storeu_si256(hp + 1, h1);
      if (j >= full) { __m256i vj = _mm256_set1_epi16((short)std::min(j, 32000)); h0 = _mm256_and_si256(h0, _mm256_cmpgt_epi16(m0, vj)); h1 = _mm256_and_si256(h1, _mm256_cmpgt_epi16(m1, vj)); }
      b0 = _mm256_max_epi16(b0, h0); b1 = _mm256_max_epi16(b1, h1); d0 = u0; l0 = h0; d1 = u1; l1 = h1;
    }
  }
  _mm256_storeu_si256((__m256i*)out, b0); _mm256_storeu_si256((__m256i*)(out + 16), b1);
}
#endif

inline void scan_block(const ScanIndex& I, int b, const i8* lut, int nq, ScanWork& W, i16* out) {
#if S3_X86
  if (isa_level() >= 2) { scan_block_avx512(I, b, lut, nq, W, out); return; }
  if (isa_level() == 1) { scan_block_avx2(I, b, lut, nq, W, out); return; }
#endif
  scan_block_ref(I, b, lut, nq, W, out);
}

// Mean raw descriptor over consecutive blocks of SBLK residues.
inline int block_means(const float* F, int L, std::vector<float>& out) {
  int nb = (L + SBLK - 1) / SBLK; out.assign((size_t)nb * NF, 0.f);
  for (int b = 0; b < nb; ++b) {
    int r0 = b * SBLK, r1 = std::min(L, r0 + SBLK); float* o = &out[(size_t)b * NF];
    for (int i = r0; i < r1; ++i) for (int a = 0; a < NF; ++a) o[a] += F[(size_t)i * NF + a];
    for (int a = 0; a < NF; ++a) o[a] /= (float)(r1 - r0);
  }
  return nb;
}

inline void make_lut(const Codebook& cb, const float* z, int nb, std::vector<i8>& lut) {
  lut.resize((size_t)nb * PM * PK);
  float a = llr_a(), b = llr_b(), c0 = PD * llr_c();
  for (int i = 0; i < nb; ++i) for (int m = 0; m < PM; ++m) for (int k = 0; k < PK; ++k) {
    float v = c0;
    for (int t = 0; t < PD; ++t) { float x = z[(size_t)i * ND + m + t * PM], y = cb.c[m][k][t]; v += a * x * y - b * (x * x + y * y); }
    lut[((size_t)i * PM + m) * PK + k] = (i8)std::lrint(std::max(-(float)SLIM, std::min((float)SLIM, v * SSCALE)));
  }
}

}  // namespace s3
