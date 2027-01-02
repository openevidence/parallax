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
  static int v = __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") ? 2 : __builtin_cpu_supports("avx2") ? 1 : 0;
#else
  static int v = 0;
#endif
  return v;
}

// S3_WIDE(result, name, (parameters), (arguments)): name_body compiled for the base instruction set and for
// AVX2, chosen at run time. Bodies fix their order of operations, so both give the same bits.
#if S3_X86
#define S3_WIDE(R, name, params, args) \
  __attribute__((target("avx2,popcnt"))) inline R name##_avx2 params { return name##_body args; } \
  inline R name params { return isa_level() >= 1 ? name##_avx2 args : name##_body args; }
#define S3_BODY __attribute__((always_inline)) inline
#else
#define S3_WIDE(R, name, params, args) inline R name params { return name##_body args; }
#define S3_BODY inline
#endif

S3_BODY int popcount64(u64 x) { return (int)__builtin_popcountll(x); }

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
inline Pose inverse(const Pose& P) { Pose Q; for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) Q.R[r * 3 + c] = P.R[c * 3 + r]; Q.t = Q.rot(P.t) * -1.f; return Q; }
inline Pose then(const Pose& P, const Pose& Q) {   // first P, then Q
  Pose R; for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) R.R[r * 3 + c] = Q.R[r * 3] * P.R[c] + Q.R[r * 3 + 1] * P.R[3 + c] + Q.R[r * 3 + 2] * P.R[6 + c];
  R.t = Q(P.t); return R;
}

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

// The same rotation, from the largest root of the characteristic polynomial of Horn's matrix (Newton's method,
// as in Theobald 2005). Jacobi rotations take over where the root is not isolated.
inline void rot_fast(const double M[9], float R[9]) {
  const double xx = M[0], xy = M[1], xz = M[2], yx = M[3], yy = M[4], yz = M[5], zx = M[6], zy = M[7], zz = M[8];
  const double nrm = xx * xx + xy * xy + xz * xz + yx * yx + yy * yy + yz * yz + zx * zx + zy * zy + zz * zz;
  if (!(nrm > 1e-100) || !(nrm < 1e100)) { rot_from_cov(M, R); return; }
  const double det = xx * (yy * zz - yz * zy) - xy * (yx * zz - yz * zx) + xz * (yx * zy - yy * zx);
  const double c2 = -2 * nrm, c1 = -8 * det;
  // Horn matrix
  const double a = xx + yy + zz, b = yz - zy, c = zx - xz, d = xy - yx, e = xx - yy - zz, f = xy + yx, g = zx + xz, h = -xx + yy - zz, i = yz + zy, j = -xx - yy + zz;
  // constant term: determinant of the 4x4
  const double s0 = a * e - b * b, s1 = a * f - c * b, s2 = a * g - d * b, s3 = b * f - c * e, s4 = b * g - d * e, s5 = c * g - d * f;
  const double t5 = h * j - i * i, t4 = f * j - g * i, t3 = f * i - g * h, t2 = c * j - d * i, t1 = c * i - d * h, t0 = c * g - d * f;
  const double c0 = s0 * t5 - s1 * t4 + s2 * t3 + s3 * t2 - s4 * t1 + s5 * t0;
  double x = std::sqrt(3 * nrm);
  for (int it = 0; it < 50; ++it) {
    double x2 = x * x, p = (x2 + c2) * x2 + c1 * x + c0, q = (4 * x2 + 2 * c2) * x + c1, dx = p / q;
    x -= dx; if (std::fabs(dx) < 1e-9 * x) break;
  }
  // adjugate row of N - x I
  const double A = a - x, E = e - x, H = h - x, J = j - x;
  double N[4][4] = {{A, b, c, d}, {b, E, f, g}, {c, f, H, i}, {d, g, i, J}};
  double best = -1, qv[4] = {1, 0, 0, 0};
  for (int r = 0; r < 4; ++r) {
    int o[3], k = 0; for (int u = 0; u < 4; ++u) if (u != r) o[k++] = u;
    double v[4], nn = 0;
    for (int col = 0; col < 4; ++col) {
      int w[3], l = 0; for (int u = 0; u < 4; ++u) if (u != col) w[l++] = u;
      const double *r0 = N[o[0]], *r1 = N[o[1]], *r2 = N[o[2]];
      double m3 = r0[w[0]] * (r1[w[1]] * r2[w[2]] - r1[w[2]] * r2[w[1]]) - r0[w[1]] * (r1[w[0]] * r2[w[2]] - r1[w[2]] * r2[w[0]]) + r0[w[2]] * (r1[w[0]] * r2[w[1]] - r1[w[1]] * r2[w[0]]);
      v[col] = ((r + col) & 1) ? -m3 : m3; nn += m3 * m3;
    }
    if (nn > best) { best = nn; for (int u = 0; u < 4; ++u) qv[u] = v[u]; }
    if (best > 1e-6 * nrm * nrm * nrm) break;
  }
  if (!(best > 1e-10 * nrm * nrm * nrm)) { rot_from_cov(M, R); return; }
  const double s = 1 / std::sqrt(best), w = qv[0] * s, X = qv[1] * s, Y = qv[2] * s, Z = qv[3] * s;
  const double Kw = a * w + b * X + c * Y + d * Z, KX = b * w + e * X + f * Y + g * Z, KY = c * w + f * X + h * Y + i * Z, KZ = d * w + g * X + i * Y + j * Z;
  const double rq = w * Kw + X * KX + Y * KY + Z * KZ;
  const double res2 = (Kw - rq * w) * (Kw - rq * w) + (KX - rq * X) * (KX - rq * X) + (KY - rq * Y) * (KY - rq * Y) + (KZ - rq * Z) * (KZ - rq * Z);
  const double lb = std::max({std::sqrt(nrm / 3.0), a, e, h, j});
  if (!(rq >= std::max(x, lb) - 1e-4 * std::sqrt(nrm)) || !(res2 <= 1e-8 * nrm)) { rot_from_cov(M, R); return; }
  double Q[9];
  Q[0] = w * w + X * X - Y * Y - Z * Z; Q[1] = 2 * (X * Y - w * Z); Q[2] = 2 * (X * Z + w * Y);
  Q[3] = 2 * (X * Y + w * Z); Q[4] = w * w - X * X + Y * Y - Z * Z; Q[5] = 2 * (Y * Z - w * X);
  Q[6] = 2 * (X * Z - w * Y); Q[7] = 2 * (Y * Z + w * X); Q[8] = w * w - X * X - Y * Y + Z * Z;
  for (int u = 0; u < 9; ++u) R[u] = (float)Q[u];
}

inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace s3
