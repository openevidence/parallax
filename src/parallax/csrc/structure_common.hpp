// Structure search: shared numeric helpers and a portable thread pool.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>
#include <string>
#include <memory>
#include <mutex>
#include <chrono>
#include <exception>
#include <functional>
#include <stdexcept>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define S3_X86 1
#else
#define S3_X86 0
#endif

namespace s3 {

using i8 = int8_t; using u8 = uint8_t; using i16 = int16_t; using u16 = uint16_t;
using i32 = int32_t; using u32 = uint32_t; using i64 = int64_t; using u64 = uint64_t;

inline int& nthreads() { static int n = (int)std::max(1u, std::thread::hardware_concurrency()); return n; }

// 0 portable, 1 AVX2, 2 AVX-512; detected once, lowered by tests to compare kernels.
inline int& isa_level() {
#if S3_X86
  static int v = __builtin_cpu_supports("avx512bw") ? 2 : __builtin_cpu_supports("avx2") ? 1 : 0;
#else
  static int v = 0;
#endif
  return v;
}

// S3_WIDE(result, name, (parameters), (arguments)): name_body compiled for the base instruction set and for
// AVX2, chosen at run time. Bodies fix their order of operations, so both give the same bits.
#if S3_X86
#define S3_WIDE(R, name, params, args) \
  __attribute__((target("avx2"))) inline R name##_avx2 params { return name##_body args; } \
  inline R name params { return isa_level() >= 1 ? name##_avx2 args : name##_body args; }
#define S3_BODY __attribute__((always_inline)) inline
#else
#define S3_WIDE(R, name, params, args) inline R name params { return name##_body args; }
#define S3_BODY inline
#endif

inline int popcount64(u64 x) {
  x = x - ((x >> 1) & 0x5555555555555555ULL);
  x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
  x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fULL;
  return (int)((x * 0x0101010101010101ULL) >> 56);
}

// Dot product with a fixed summation order, so that every instruction set gives the same bits.
template <int N> S3_BODY float dotn(const float* x, const float* y) {
  static_assert(N % 8 == 0, "multiple of eight");
  float a[8] = {0};
  for (int i = 0; i < N; i += 8) for (int k = 0; k < 8; ++k) a[k] += x[i + k] * y[i + k];
  return ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]));
}

// Run f(worker, i) for i in [0,n). Each item is independent, so results do not depend on scheduling.
template <class F>
void parfor(i64 n, F f, i64 grain = 1) {
  int nt = (int)std::min<i64>(nthreads(), std::max<i64>(1, (n + grain - 1) / grain));
  if (nt <= 1) { for (i64 i = 0; i < n; ++i) f(0, i); return; }
  std::atomic<i64> next{0}; std::exception_ptr err; std::mutex mu;
  auto work = [&](int w) {
    try {
      for (;;) {
        i64 a = next.fetch_add(grain);
        if (a >= n) break;
        i64 b = std::min(n, a + grain);
        for (i64 i = a; i < b; ++i) f(w, i);
      }
    } catch (...) { std::lock_guard<std::mutex> lk(mu); if (!err) err = std::current_exception(); next = n; }
  };
  std::vector<std::thread> th;
  for (int w = 1; w < nt; ++w) th.emplace_back(work, w);
  work(0);
  for (auto& t : th) t.join();
  if (err) std::rethrow_exception(err);
}

struct V3 {
  float x = 0, y = 0, z = 0;
  V3() = default;
  V3(float a, float b, float c) : x(a), y(b), z(c) {}
  V3 operator+(const V3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  V3 operator-(const V3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  V3 operator*(float s) const { return {x * s, y * s, z * s}; }
  V3& operator+=(const V3& o) { x += o.x; y += o.y; z += o.z; return *this; }
};
inline float dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float norm2(const V3& a) { return dot(a, a); }
inline float norm(const V3& a) { return std::sqrt(dot(a, a)); }
inline V3 unit(const V3& a) { float n = norm(a); return n > 1e-12f ? a * (1.0f / n) : V3(); }

inline float sq(float x) { return x * x; }
// Cauchy kernel: 1 at 0, 1/2 at d = s.
inline float kern(float d2, float s2) { return s2 / (s2 + d2); }

inline u64 mix64(u64 x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Symmetric 3x3 eigen decomposition (Jacobi), eigenvalues descending, vectors in columns of V.
inline void eig3(const double A0[3][3], double w[3], double V[3][3]) {
  double A[3][3];
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { A[i][j] = A0[i][j]; V[i][j] = i == j; }
  for (int sweep = 0; sweep < 32; ++sweep) {
    double off = std::fabs(A[0][1]) + std::fabs(A[0][2]) + std::fabs(A[1][2]);
    double dg = std::fabs(A[0][0]) + std::fabs(A[1][1]) + std::fabs(A[2][2]);
    if (off <= 1e-15 * (dg + 1e-300)) break;
    for (int p = 0; p < 2; ++p) for (int q = p + 1; q < 3; ++q) {
      if (std::fabs(A[p][q]) < 1e-300) continue;
      double th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1));
      double c = 1 / std::sqrt(t * t + 1), s = t * c;
      for (int k = 0; k < 3; ++k) { double a = A[k][p], b = A[k][q]; A[k][p] = c * a - s * b; A[k][q] = s * a + c * b; }
      for (int k = 0; k < 3; ++k) { double a = A[p][k], b = A[q][k]; A[p][k] = c * a - s * b; A[q][k] = s * a + c * b; }
      for (int k = 0; k < 3; ++k) { double a = V[k][p], b = V[k][q]; V[k][p] = c * a - s * b; V[k][q] = s * a + c * b; }
    }
  }
  int o[3] = {0, 1, 2};
  std::sort(o, o + 3, [&](int a, int b) { return A[a][a] > A[b][b]; });
  double W[3][3];
  for (int j = 0; j < 3; ++j) { w[j] = A[o[j]][o[j]]; for (int i = 0; i < 3; ++i) W[i][j] = V[i][o[j]]; }
  std::memcpy(V, W, sizeof W);
}

struct Pose {  // y = R x + t
  float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  V3 t;
  V3 rot(const V3& v) const { return {R[0] * v.x + R[1] * v.y + R[2] * v.z, R[3] * v.x + R[4] * v.y + R[5] * v.z, R[6] * v.x + R[7] * v.y + R[8] * v.z}; }
  V3 operator()(const V3& v) const { return rot(v) + t; }
};

// Optimal rotation from covariance M = sum w a b^T (Horn quaternion method, power-free Jacobi on 4x4).
inline void rot_from_cov(const double M[9], float R[9]) {
  double Sxx = M[0], Sxy = M[1], Sxz = M[2], Syx = M[3], Syy = M[4], Syz = M[5], Szx = M[6], Szy = M[7], Szz = M[8];
  double N[4][4] = {{Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx},
                    {Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz},
                    {Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy},
                    {Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz}};
  double V[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
  double scale = 0; for (int i = 0; i < 9; ++i) scale += std::fabs(M[i]);
  if (!(scale > 0)) { for (int i = 0; i < 9; ++i) R[i] = (i % 4 == 0); return; }
  for (int sweep = 0; sweep < 24; ++sweep) {
    double off = 0;
    for (int p = 0; p < 3; ++p) for (int q = p + 1; q < 4; ++q) off += std::fabs(N[p][q]);
    if (off <= 1e-12 * scale) break;
    for (int p = 0; p < 3; ++p) for (int q = p + 1; q < 4; ++q) {
      if (std::fabs(N[p][q]) < 1e-300) continue;
      double th = (N[q][q] - N[p][p]) / (2 * N[p][q]);
      double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1));
      double c = 1 / std::sqrt(t * t + 1), s = t * c;
      for (int k = 0; k < 4; ++k) { double a = N[k][p], b = N[k][q]; N[k][p] = c * a - s * b; N[k][q] = s * a + c * b; }
      for (int k = 0; k < 4; ++k) { double a = N[p][k], b = N[q][k]; N[p][k] = c * a - s * b; N[q][k] = s * a + c * b; }
      for (int k = 0; k < 4; ++k) { double a = V[k][p], b = V[k][q]; V[k][p] = c * a - s * b; V[k][q] = s * a + c * b; }
    }
  }
  int b = 0; for (int i = 1; i < 4; ++i) if (N[i][i] > N[b][b]) b = i;
  double w = V[0][b], x = V[1][b], y = V[2][b], z = V[3][b];
  double Q[9];
  Q[0] = w * w + x * x - y * y - z * z; Q[1] = 2 * (x * y - w * z); Q[2] = 2 * (x * z + w * y);
  Q[3] = 2 * (x * y + w * z); Q[4] = w * w - x * x + y * y - z * z; Q[5] = 2 * (y * z - w * x);
  Q[6] = 2 * (x * z - w * y); Q[7] = 2 * (y * z + w * x); Q[8] = w * w - x * x - y * y + z * z;
  for (int i = 0; i < 9; ++i) R[i] = (float)Q[i];
}

inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace s3
