// Structure search: vector operations shared by the kernels. Every kernel is written once against these
// operations and compiled for each instruction set; each lane does the same arithmetic in the same order,
// so all instruction sets give the same bits.
#pragma once
#include "structure_common.hpp"

namespace s3 {

#if defined(__GNUC__) || defined(__clang__)
#define S3_INL inline __attribute__((always_inline))
#else
#define S3_INL inline
#endif

// Portable version: one lane.
struct V1 {
  static constexpr int W = 1;
  typedef float F; typedef u32 M;
  S3_INL static F set(float x) { return x; }
  S3_INL static F load(const float* p) { return *p; }
  S3_INL static void store(float* p, F a) { *p = a; }
  S3_INL static F add(F a, F b) { return a + b; }
  S3_INL static F sub(F a, F b) { return a - b; }
  S3_INL static F mul(F a, F b) { return a * b; }
  S3_INL static F div(F a, F b) { return a / b; }
  S3_INL static F max(F a, F b) { return a > b ? a : b; }   // max(a, b) = a > b ? a : b
  S3_INL static F sqrt(F a) { return std::sqrt(a); }
  S3_INL static F abs(F a) { return std::fabs(a); }
  S3_INL static M gt(F a, F b) { return a > b; }
  S3_INL static M ge(F a, F b) { return a >= b; }
  S3_INL static M band(M a, M b) { return a & b; }
  S3_INL static M bor(M a, M b) { return a | b; }
  S3_INL static F sel(M m, F a, F b) { return m ? a : b; }   // m ? a : b
  S3_INL static u32 bits(M m) { return m; }
  S3_INL static float hmax(F a) { return a; }
  // Append the lanes set in mk, in order; may write up to W entries. Returns their number.
  S3_INL static int emit(i32* j, float* o, const i32* idx, F v, u32 mk) { *j = *idx; *o = v; return (int)mk; }
  // dot products of 32 int16: b holds, for each pair of dimensions, W pairs
  S3_INL static F idot(const i16* a, const i16* b, int stride) { i32 s = 0; for (int d = 0; d < 32; ++d) s += (i32)a[d] * b[(d >> 1) * stride + (d & 1)]; return (float)s; }
  S3_INL static void bytes(u8* p, M e, M f, M s2, M s3, M z) { u8 st = z ? 0 : s3 ? 3 : s2 ? 2 : 1; *p = (u8)(st | (e ? 4 : 0) | (f ? 8 : 0)); }
};

#if S3_X86
#define S3_T8 __attribute__((target("avx2,popcnt,bmi,bmi2"), always_inline)) inline
struct V8 {
  static constexpr int W = 8;
  typedef __m256 F; typedef __m256 M;
  S3_T8 static F set(float x) { return _mm256_set1_ps(x); }
  S3_T8 static F load(const float* p) { return _mm256_loadu_ps(p); }
  S3_T8 static void store(float* p, F a) { _mm256_storeu_ps(p, a); }
  S3_T8 static F add(F a, F b) { return _mm256_add_ps(a, b); }
  S3_T8 static F sub(F a, F b) { return _mm256_sub_ps(a, b); }
  S3_T8 static F mul(F a, F b) { return _mm256_mul_ps(a, b); }
  S3_T8 static F div(F a, F b) { return _mm256_div_ps(a, b); }
  S3_T8 static F max(F a, F b) { return _mm256_max_ps(a, b); }
  S3_T8 static F sqrt(F a) { return _mm256_sqrt_ps(a); }
  S3_T8 static F abs(F a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a); }
  S3_T8 static M gt(F a, F b) { return _mm256_cmp_ps(a, b, _CMP_GT_OQ); }
  S3_T8 static M ge(F a, F b) { return _mm256_cmp_ps(a, b, _CMP_GE_OQ); }
  S3_T8 static M band(M a, M b) { return _mm256_and_ps(a, b); }
  S3_T8 static M bor(M a, M b) { return _mm256_or_ps(a, b); }
  S3_T8 static F sel(M m, F a, F b) { return _mm256_blendv_ps(b, a, m); }
  S3_T8 static u32 bits(M m) { return (u32)_mm256_movemask_ps(m); }
  S3_T8 static F idot(const i16* a, const i16* b, int stride) {
    __m256i s0 = _mm256_setzero_si256(), s1 = s0;
    for (int d = 0; d < 16; d += 2) {
      i32 x0, x1; std::memcpy(&x0, a + 2 * d, 4); std::memcpy(&x1, a + 2 * d + 2, 4);
      s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_set1_epi32(x0), _mm256_loadu_si256((const __m256i*)(b + d * stride))));
      s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_set1_epi32(x1), _mm256_loadu_si256((const __m256i*)(b + (d + 1) * stride))));
    }
    return _mm256_cvtepi32_ps(_mm256_add_epi32(s0, s1));
  }
  S3_T8 static void bytes(u8* p, M e, M f, M s2, M s3, M z) {
    __m256i c = _mm256_set1_epi32(1);
    c = _mm256_blendv_epi8(c, _mm256_set1_epi32(2), _mm256_castps_si256(s2));
    c = _mm256_blendv_epi8(c, _mm256_set1_epi32(3), _mm256_castps_si256(s3));
    c = _mm256_andnot_si256(_mm256_castps_si256(z), c);
    c = _mm256_or_si256(c, _mm256_and_si256(_mm256_castps_si256(e), _mm256_set1_epi32(4)));
    c = _mm256_or_si256(c, _mm256_and_si256(_mm256_castps_si256(f), _mm256_set1_epi32(8)));
    __m128i x = _mm_packs_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1));
    _mm_storel_epi64((__m128i*)p, _mm_packus_epi16(x, x));
  }
  S3_T8 static int emit(i32* j, float* o, const i32* idx, F v, u32 mk) { float w[8]; _mm256_storeu_ps(w, v); int k = 0; for (; mk; mk &= mk - 1) { int r = __builtin_ctz(mk); j[k] = idx[r]; o[k++] = w[r]; } return k; }
  S3_T8 static float hmax(F a) {
    __m128 x = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    x = _mm_max_ps(x, _mm_movehl_ps(x, x)); x = _mm_max_ss(x, _mm_shuffle_ps(x, x, 1)); return _mm_cvtss_f32(x);
  }
};
#define S3_T16 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt,bmi,bmi2"), always_inline)) inline
struct V16 {
  static constexpr int W = 16;
  typedef __m512 F; typedef __mmask16 M;
  S3_T16 static F set(float x) { return _mm512_set1_ps(x); }
  S3_T16 static F load(const float* p) { return _mm512_loadu_ps(p); }
  S3_T16 static void store(float* p, F a) { _mm512_storeu_ps(p, a); }
  S3_T16 static F add(F a, F b) { return _mm512_add_ps(a, b); }
  S3_T16 static F sub(F a, F b) { return _mm512_sub_ps(a, b); }
  S3_T16 static F mul(F a, F b) { return _mm512_mul_ps(a, b); }
  S3_T16 static F div(F a, F b) { return _mm512_div_ps(a, b); }
  S3_T16 static F max(F a, F b) { return _mm512_max_ps(a, b); }
  S3_T16 static F sqrt(F a) { return _mm512_sqrt_ps(a); }
  S3_T16 static F abs(F a) { return _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a), _mm512_set1_epi32(0x7fffffff))); }
  S3_T16 static M gt(F a, F b) { return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ); }
  S3_T16 static M ge(F a, F b) { return _mm512_cmp_ps_mask(a, b, _CMP_GE_OQ); }
  S3_T16 static M band(M a, M b) { return (__mmask16)(a & b); }
  S3_T16 static M bor(M a, M b) { return (__mmask16)(a | b); }
  S3_T16 static F sel(M m, F a, F b) { return _mm512_mask_blend_ps(m, b, a); }
  S3_T16 static u32 bits(M m) { return (u32)m; }
  S3_T16 static F idot(const i16* a, const i16* b, int stride) {
    __m512i s0 = _mm512_setzero_si512(), s1 = s0;
    for (int d = 0; d < 16; d += 2) {
      i32 x0, x1; std::memcpy(&x0, a + 2 * d, 4); std::memcpy(&x1, a + 2 * d + 2, 4);
      s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(_mm512_set1_epi32(x0), _mm512_loadu_si512(b + d * stride)));
      s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(_mm512_set1_epi32(x1), _mm512_loadu_si512(b + (d + 1) * stride)));
    }
    return _mm512_cvtepi32_ps(_mm512_add_epi32(s0, s1));
  }
  S3_T16 static void bytes(u8* p, M e, M f, M s2, M s3, M z) {
    __m512i c = _mm512_set1_epi32(1);
    c = _mm512_mask_mov_epi32(c, s2, _mm512_set1_epi32(2));
    c = _mm512_mask_mov_epi32(c, s3, _mm512_set1_epi32(3));
    c = _mm512_maskz_mov_epi32((__mmask16)~z, c);
    c = _mm512_mask_add_epi32(c, e, c, _mm512_set1_epi32(4));
    c = _mm512_mask_add_epi32(c, f, c, _mm512_set1_epi32(8));
    _mm_storeu_si128((__m128i*)p, _mm512_cvtepi32_epi8(c));
  }
  S3_T16 static int emit(i32* j, float* o, const i32* idx, F v, u32 mk) { _mm512_storeu_ps(o, _mm512_maskz_compress_ps((__mmask16)mk, v)); _mm512_storeu_si512(j, _mm512_maskz_compress_epi32((__mmask16)mk, _mm512_loadu_si512(idx))); return __builtin_popcount(mk); }
  S3_T16 static float hmax(F a) { return _mm512_reduce_max_ps(a); }
};
#endif

#define S3_V V1
#define S3_K(n) n##_k1
#define S3_FN static
#include "structure_kern.hpp"
#undef S3_V
#undef S3_K
#undef S3_FN
#if S3_X86
#define S3_V V8
#define S3_K(n) n##_k8
#define S3_FN __attribute__((target("avx2,popcnt,bmi,bmi2"))) static
#include "structure_kern.hpp"
#undef S3_V
#undef S3_K
#undef S3_FN
#define S3_V V16
#define S3_K(n) n##_k16
#define S3_FN __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,popcnt,bmi,bmi2"))) static
#include "structure_kern.hpp"
#undef S3_V
#undef S3_K
#undef S3_FN
#define S3_CALL(n, ...) (isa_level() >= 2 ? n##_k16(__VA_ARGS__) : isa_level() == 1 ? n##_k8(__VA_ARGS__) : n##_k1(__VA_ARGS__))
#else
#define S3_CALL(n, ...) n##_k1(__VA_ARGS__)
#endif

}  // namespace s3
