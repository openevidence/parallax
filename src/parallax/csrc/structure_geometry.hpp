// Structure search: per-chain geometry derived from the CA trace alone, so that CA-only and low-resolution
// models are treated exactly like high-resolution ones.
#pragma once
#include "structure_common.hpp"

namespace s3 {

constexpr float CA_BOND = 3.8f;   // length of the virtual CA-CA bond (A)
constexpr float R_NB = 16.0f;     // radius of the contact neighbourhood (A)
constexpr int ND = 32;            // size of the projected residue descriptor

struct Nb { i32 j; float d; };
constexpr int NB_MAX = 256;         // no real residue has more neighbours within R_NB; bounds collapsed coordinates

// Uniform grid over points for fixed-radius queries.
struct Grid {
  float h = R_NB; V3 lo; int nx = 1, ny = 1, nz = 1;
  std::vector<i32> start, idx, cid, fill;
  void build(const V3* p, int n, float cell) {
    h = cell; lo = n ? p[0] : V3(); V3 hi = lo;
    for (int i = 0; i < n; ++i) { const V3& v = p[i]; lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)}; hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)}; }
    double ex = (double)hi.x - lo.x, ey = (double)hi.y - lo.y, ez = (double)hi.z - lo.z;
    for (;;) {  // keep the cell table proportional to the number of points
      double a = std::floor(ex / h) + 1, b = std::floor(ey / h) + 1, c = std::floor(ez / h) + 1;
      if (a * b * c <= 32.0 * n + 2048) { nx = (int)a; ny = (int)b; nz = (int)c; break; }
      h *= 1.5f;
    }
    start.assign((size_t)nx * ny * nz + 1, 0); idx.resize(n); cid.resize(n);
    for (int i = 0; i < n; ++i) {
      int a = std::min(nx - 1, (int)((p[i].x - lo.x) / h)), b = std::min(ny - 1, (int)((p[i].y - lo.y) / h)), c = std::min(nz - 1, (int)((p[i].z - lo.z) / h));
      cid[i] = (a * ny + b) * nz + c; start[cid[i] + 1]++;
    }
    for (size_t c = 1; c < start.size(); ++c) start[c] += start[c - 1];
    fill.assign(start.begin(), start.end() - 1);
    for (int i = 0; i < n; ++i) idx[fill[cid[i]]++] = i;
  }
  template <class F> void around(const V3& v, F f) const {
    float fx = (v.x - lo.x) / h, fy = (v.y - lo.y) / h, fz = (v.z - lo.z) / h;
    if (!(fx > -1 && fy > -1 && fz > -1 && fx < nx + 1 && fy < ny + 1 && fz < nz + 1)) return;
    int i = (int)std::floor(fx), j = (int)std::floor(fy), k = (int)std::floor(fz);
    int k0 = std::max(0, k - 1), k1 = std::min(nz - 1, k + 1);
    for (int a = std::max(0, i - 1); a <= std::min(nx - 1, i + 1); ++a)
      for (int b = std::max(0, j - 1); b <= std::min(ny - 1, j + 1); ++b) {
        int c0 = (a * ny + b) * nz;
        for (int q = start[c0 + k0], e = start[c0 + k1 + 1]; q < e; ++q) f(idx[q]);
      }
  }
};

// Compact-support window: 1 at distance 0, vanishing with zero slope at the radius.
inline float win(float d2, float R2) { float u = 1.0f - d2 / R2; return u > 0 ? u * u : 0.0f; }

// Residues sorted along x, the long axis of the canonical frame: everything near a point lies in one run.
// Columns: smoothed position, tangent, side-chain direction.
struct Sweep {
  std::vector<float> v[9]; std::vector<i32> idx;
  void build(const std::vector<V3>& s, const std::vector<V3>& t, const std::vector<V3>& cb) {
    const int n = (int)s.size(); idx.resize(n); std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](i32 a, i32 b) { return s[a].x != s[b].x ? s[a].x < s[b].x : a < b; });
    const std::vector<V3>* src[3] = {&s, &t, &cb};
    for (int k = 0; k < 9; ++k) v[k].resize(n);
    for (int k = 0; k < 3; ++k) for (int q = 0; q < n; ++q) { const V3& p = (*src[k])[idx[q]]; v[3 * k][q] = p.x; v[3 * k + 1][q] = p.y; v[3 * k + 2][q] = p.z; }
    tabulate();
  }
  // A run holding every entry within R of x, found through a table of starts (slots of at least 1 A).
  std::vector<i32> start; float x0 = 0, inv = 1;
  void tabulate() {
    const int n = (int)idx.size(); x0 = n ? v[0][0] : 0; const float ext = n ? v[0][n - 1] - x0 : 0; inv = 1 / std::max(1.0f, ext / (float)(4 * n + 64));
    const int k = (int)(ext * inv) + 2; start.assign((size_t)k + 1, n); for (int q = n - 1; q >= 0; --q) start[(size_t)((v[0][q] - x0) * inv)] = q;
    for (int q = k - 1; q >= 0; --q) start[q] = std::min(start[q], start[q + 1]);
  }
  std::pair<int, int> run(float x, float R) const {
    const float last = (float)(start.size() - 1); auto slot = [&](float y) { float s = (y - x0) * inv; return (size_t)(s > 0 ? std::min(s, last) : 0); };
    return {start[slot(x - R)], start[std::min((size_t)last, slot(x + R) + 1)]};
  }
};

// Match of one residue (position p, tangent t, side chain c) with entries [a, b) of a sweep:
// (1 - d2 / R2)^2 * ((1 + cos tangents) / 2)^2 * (1 + cos side chains) / 2 - shift.
// Writes the entries where it is positive and returns their number. Both versions do the same operations
// on each entry, so they give the same bits.
struct Probe { V3 p, t, c; float invR2, shift; };
inline int match_ref(const Sweep& S, int a, int b, const Probe& P, i32* at, float* val) {
  constexpr int BT = 64; float w[BT]; int k = 0;
  const float *X = S.v[0].data(), *Y = S.v[1].data(), *Z = S.v[2].data(), *TX = S.v[3].data(), *TY = S.v[4].data(), *TZ = S.v[5].data(), *CX = S.v[6].data(), *CY = S.v[7].data(), *CZ = S.v[8].data();
  for (int q = a; q < b; q += BT) {
    const int e = std::min(BT, b - q);
    for (int r = 0; r < e; ++r) {
      const int i = q + r; float dx = P.p.x - X[i], dy = P.p.y - Y[i], dz = P.p.z - Z[i], u = 1.0f - (dx * dx + dy * dy + dz * dz) * P.invR2;
      float o = 0.5f + 0.5f * (P.t.x * TX[i] + P.t.y * TY[i] + P.t.z * TZ[i]), h = 0.5f + 0.5f * (P.c.x * CX[i] + P.c.y * CY[i] + P.c.z * CZ[i]);
      w[r] = u > 0 ? u * u * (o * o) * h - P.shift : -1.0f;
    }
    for (int r = 0; r < e; ++r) if (w[r] > 0) { at[k] = q + r; val[k++] = w[r]; }
  }
  return k;
}
#if S3_X86
__attribute__((target("avx2"))) inline int match_avx2(const Sweep& S, int a, int b, const Probe& P, i32* at, float* val) {
  const __m256 px = _mm256_set1_ps(P.p.x), py = _mm256_set1_ps(P.p.y), pz = _mm256_set1_ps(P.p.z), one = _mm256_set1_ps(1.0f), half = _mm256_set1_ps(0.5f), inv = _mm256_set1_ps(P.invR2), zero = _mm256_setzero_ps();
  const float *X = S.v[0].data(), *Y = S.v[1].data(), *Z = S.v[2].data(); int k = 0, q = a; alignas(32) float d[8];
  auto cosine = [&](const V3& t, int col, int i) __attribute__((target("avx2"))) {
    __m256 s = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(t.x), _mm256_loadu_ps(S.v[col].data() + i)), _mm256_mul_ps(_mm256_set1_ps(t.y), _mm256_loadu_ps(S.v[col + 1].data() + i)));
    return _mm256_add_ps(half, _mm256_mul_ps(half, _mm256_add_ps(s, _mm256_mul_ps(_mm256_set1_ps(t.z), _mm256_loadu_ps(S.v[col + 2].data() + i)))));
  };
  for (; q + 8 <= b; q += 8) {
    __m256 x = _mm256_sub_ps(px, _mm256_loadu_ps(X + q)), y = _mm256_sub_ps(py, _mm256_loadu_ps(Y + q)), z = _mm256_sub_ps(pz, _mm256_loadu_ps(Z + q));
    __m256 u = _mm256_sub_ps(one, _mm256_mul_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(x, x), _mm256_mul_ps(y, y)), _mm256_mul_ps(z, z)), inv)), in = _mm256_cmp_ps(u, zero, _CMP_GT_OQ);
    if (!_mm256_movemask_ps(in)) continue;
    __m256 o = cosine(P.t, 3, q), h = cosine(P.c, 6, q), w = _mm256_sub_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(u, u), _mm256_mul_ps(o, o)), h), _mm256_set1_ps(P.shift));
    unsigned m = (unsigned)_mm256_movemask_ps(_mm256_and_ps(in, _mm256_cmp_ps(w, zero, _CMP_GT_OQ))); if (!m) continue;
    _mm256_store_ps(d, w); for (; m; m &= m - 1) { int r = __builtin_ctz(m); at[k] = q + r; val[k++] = d[r]; }
  }
  return k + match_ref(S, q, b, P, at + k, val + k);
}
#endif
inline int match_row(const Sweep& S, int a, int b, const Probe& P, i32* at, float* val) {
#if S3_X86
  if (isa_level() >= 1) return match_avx2(S, a, b, P, at, val);
#endif
  return match_ref(S, a, b, P, at, val);
}

struct Chain {
  int L = 0;
  u64 uid = 0;
  std::vector<V3> ca;                // CA in the chain's canonical frame
  std::vector<u8> aa, cut;           // residue type; cut[i] marks a chain break before i
  std::vector<i16> rama;             // bins of the backbone torsions phi and psi, or -1 (needs N, CA and C)
  float reading[4] = {0.25f, 0.25f, 0.25f, 0.25f};   // as given, ends exchanged, mirrored, both: probability of each
  double frame[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, origin[3] = {0, 0, 0};   // input = frame * internal + origin
  std::vector<i32> src;              // index of each kept residue in the input (queries only)
  std::vector<V3> s, t, n;           // smoothed trace, tangent, core-facing axis
  std::vector<V3> cb;                // side-chain direction
  std::vector<i8> cba;               // the same from the backbone atoms, times 127; zero where they are missing
  std::vector<float> nw, hel, ext, chi, bur, brg;
  std::vector<i32> seg0, seg1;
  std::vector<i32> nbo; std::vector<Nb> nb;
  std::vector<i8> desc;              // L*ND
  std::vector<float> bias;
  float faa[21] = {0};
  float bg_mean = 0, bg_sd = 1;      // predicted score against unrelated chains: mean and standard deviation
  Sweep near;                        // for superposition queries
};

// Soft beta-bridge weight: paired strands run 4.8 A apart, parallel or antiparallel.
inline float bridge_w(const Chain& c, int i, int j, float d) {
  if (d >= 8.f) return 0.f;
  float ct = dot(c.t[i], c.t[j]);
  return kern(sq(d - 4.8f), 1.0f) * ct * ct * std::sqrt(c.ext[i] * c.ext[j]) * 1.5f * win(d * d, 64.f);
}

// Raw coordinates: `stride` scalars per residue, the CA triple starting at `ca_at`.
constexpr int RG = 36;               // torsion bins of 10 degrees

struct Coords {
  const void* X = nullptr; bool f64 = true; int stride = 15, ca_at = 3;
  void get(i64 i, double* p, int atom = 0) const {   // atom relative to the CA
    size_t o = (size_t)i * stride + ca_at + 3 * atom;
    if (f64) { const double* q = (const double*)X + o; p[0] = q[0]; p[1] = q[1]; p[2] = q[2]; }
    else { const float* q = (const float*)X + o; p[0] = q[0]; p[1] = q[1]; p[2] = q[2]; }
  }
};

// Torsion about b-c in bins, or -1 when undefined.
inline int torsion_bin(const double* a, const double* b, const double* c, const double* d) {
  double u[3], v[3], w[3]; for (int k = 0; k < 3; ++k) { u[k] = b[k] - a[k]; v[k] = c[k] - b[k]; w[k] = d[k] - c[k]; }
  double n[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]}, m[3] = {v[1] * w[2] - v[2] * w[1], v[2] * w[0] - v[0] * w[2], v[0] * w[1] - v[1] * w[0]};
  double y = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) * (u[0] * m[0] + u[1] * m[1] + u[2] * m[2]), x = n[0] * m[0] + n[1] * m[1] + n[2] * m[2];
  if (!std::isfinite(x) || !std::isfinite(y) || (x == 0 && y == 0)) return -1;
  return std::min(RG - 1, std::max(0, (int)((std::atan2(y, x) / 3.14159265358979323846 + 1) * (RG / 2))));
}
// phi and psi of every residue whose neighbours on both sides are bonded to it.
inline void torsions(Chain& c, const Coords& X, i64 r0) {
  c.rama.assign((size_t)c.L * 2, -1); if (X.stride < 9 || X.ca_at != 3) return;
  for (int i = 1; i + 1 < c.L; ++i) if (!c.cut[i] && !c.cut[i + 1]) {
    double p[5][3]; X.get(r0 + c.src[i - 1], p[0], 1); for (int a = 0; a < 3; ++a) X.get(r0 + c.src[i], p[a + 1], a - 1); X.get(r0 + c.src[i + 1], p[4], -1);
    int f = torsion_bin(p[0], p[1], p[2], p[3]), s = torsion_bin(p[1], p[2], p[3], p[4]);
    if (f >= 0 && s >= 0) { c.rama[2 * (size_t)i] = (i16)f; c.rama[2 * (size_t)i + 1] = (i16)s; }
  }
}

// Read raw coordinates. Residues without a finite CA are dropped.
// Centering and rotation into the principal frame happen in double precision.
inline void ingest(Chain& c, const Coords& X, i64 r0, const u8* aa, const u8* brk, int L0) {
  std::vector<int> keep; c.cut.clear();
  bool pend = true; double p[3];
  for (int i = 0; i < L0; ++i) {
    X.get(r0 + i, p);
    if (brk && brk[i]) pend = true;
    bool ok = true;
    for (int k = 0; k < 3; ++k) ok = ok && std::isfinite(p[k]) && std::fabs(p[k]) < 1e9;
    if (!ok) { pend = true; continue; }
    keep.push_back(i); c.cut.push_back(pend); pend = false;
  }
  int L = c.L = (int)keep.size();
  c.src.assign(keep.begin(), keep.end());
  c.ca.assign(L, V3()); c.aa.assign(L, 20);
  for (int i = 0; i < L; ++i) c.aa[i] = aa ? std::min<u8>(aa[keep[i]], 20) : 20;
  if (L == 0) return;
  std::vector<double> P((size_t)L * 3);
  double mu[3] = {0, 0, 0};
  for (int i = 0; i < L; ++i) { double* q = &P[(size_t)i * 3]; X.get(r0 + keep[i], q); for (int k = 0; k < 3; ++k) mu[k] += q[k]; }
  for (int k = 0; k < 3; ++k) mu[k] /= L;
  double C[3][3] = {{0}};
  for (int i = 0; i < L; ++i) {
    double* p = &P[(size_t)i * 3];
    for (int k = 0; k < 3; ++k) p[k] -= mu[k];
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) C[a][b] += p[a] * p[b];
  }
  double w[3], V[3][3]; eig3(C, w, V);
  for (int a = 0; a < 2; ++a) {
    double m = 0;
    for (int i = 0; i < L; ++i) { const double* p = &P[(size_t)i * 3]; m += (2.0 * i - (L - 1)) * (p[0] * V[0][a] + p[1] * V[1][a] + p[2] * V[2][a]); }
    if (m < 0) for (int k = 0; k < 3; ++k) V[k][a] = -V[k][a];
  }
  V[0][2] = V[1][0] * V[2][1] - V[2][0] * V[1][1];
  V[1][2] = V[2][0] * V[0][1] - V[0][0] * V[2][1];
  V[2][2] = V[0][0] * V[1][1] - V[1][0] * V[0][1];
  for (int a = 0; a < 3; ++a) { c.origin[a] = mu[a]; for (int b = 0; b < 3; ++b) c.frame[a * 3 + b] = V[a][b]; }
  // Snapping to a 1/256 A lattice, far below experimental precision, removes round-off left by rigid motion.
  for (int i = 0; i < L; ++i) {
    const double* p = &P[(size_t)i * 3]; float q[3];
    for (int a = 0; a < 3; ++a) q[a] = (float)(std::nearbyint((p[0] * V[0][a] + p[1] * V[1][a] + p[2] * V[2][a]) * 256.0) / 256.0);
    c.ca[i] = V3(q[0], q[1], q[2]);
  }
  // Side-chain direction from N, CA and C by ideal tetrahedral geometry.
  c.cba.assign((size_t)L * 3, 0);
  if (X.stride >= 9 && X.ca_at == 3) for (int i = 0; i < L; ++i) {
    double a[3][3], b[3], e[3]; for (int k = 0; k < 3; ++k) X.get(r0 + keep[i], a[k], k - 1);
    for (int k = 0; k < 3; ++k) { b[k] = a[1][k] - a[0][k]; e[k] = a[2][k] - a[1][k]; }
    double d[3], m = 0; for (int k = 0; k < 3; ++k) { int u = (k + 1) % 3, v = (k + 2) % 3; d[k] = 0.56802827 * b[k] - 0.54067466 * e[k] - 0.58273431 * (b[u] * e[v] - b[v] * e[u]); m += d[k] * d[k]; }
    m = std::sqrt(m); if (!(m > 0.5 && m < 5)) continue;
    for (int k = 0; k < 3; ++k) c.cba[(size_t)i * 3 + k] = (i8)std::nearbyint((d[0] * V[0][k] + d[1] * V[1][k] + d[2] * V[2][k]) / m * 127);
  }
  // A step longer than 1.25 virtual bonds cannot be a peptide link.
  for (int i = 1; i < L; ++i) if (norm(c.ca[i] - c.ca[i - 1]) > 1.25f * CA_BOND) c.cut[i] = 1;
  torsions(c, X, r0);
}

// Content identifier: depends on sequence and breaks only, so it is exactly invariant to rigid motion.
inline u64 chain_uid(const Chain& c) {
  u64 h = mix64((u64)c.L + 0x51ed);
  for (int i = 0; i < c.L; ++i) h = mix64(h ^ ((u64)c.aa[i] + 1 + ((u64)c.cut[i] << 8)));
  return h;
}

// describe: also what only the descriptors need (conformation and strand pairing).
inline void derive(Chain& c, bool describe = true) {
  int L = c.L;
  c.uid = chain_uid(c);
  c.s.assign(L, V3()); c.t.assign(L, V3()); c.n.assign(L, V3());
  c.nw.assign(L, 0); c.hel.assign(L, 0); c.ext.assign(L, 0); c.chi.assign(L, 0); c.bur.assign(L, 0); c.brg.assign(L, 0);
  c.seg0.assign(L, 0); c.seg1.assign(L, 0); c.nbo.assign((size_t)L + 1, 0); c.nb.clear();
  std::fill(c.faa, c.faa + 21, 0.f);
  float tot = 0;
  for (int i = 0; i < L; ++i) if (c.aa[i] < 20) { c.faa[c.aa[i]] += 1; tot += 1; }
  for (int a = 0; a < 20; ++a) c.faa[a] /= tot + 1e-9f;
  if (L == 0) return;
  for (int i = 0; i < L;) { int j = i + 1; while (j < L && !c.cut[j]) ++j; for (int k = i; k < j; ++k) { c.seg0[k] = i; c.seg1[k] = j; } i = j; }

  // Binomial smoothing removes the period-2 pleat of strands and most of the helical period.
  static const float BW[5] = {1, 4, 6, 4, 1};
  for (int i = 0; i < L; ++i) {
    int r = std::min(2, std::min(i - c.seg0[i], c.seg1[i] - 1 - i));
    if (r == 2) { V3 acc; for (int k = -2; k <= 2; ++k) acc += c.ca[i + k] * BW[k + 2]; c.s[i] = acc * (1.f / 16); }
    else if (r == 1) c.s[i] = (c.ca[i - 1] + c.ca[i] * 2 + c.ca[i + 1]) * 0.25f;
    else c.s[i] = c.ca[i];
  }
  for (int i = 0; i < L; ++i) {
    int a = std::max(c.seg0[i], i - 2), b = std::min(c.seg1[i] - 1, i + 2);
    int a1 = std::max(c.seg0[i], i - 1), b1 = std::min(c.seg1[i] - 1, i + 1);
    c.t[i] = unit((c.s[b] - c.s[a]) + (c.s[b1] - c.s[a1]));
  }
  // Side-chain direction: from the atoms, else from three consecutive CA atoms (Park and Levitt 1996: 37.6 degrees off the
  // bisector). It alternates along strands and distinguishes the two directions of a helix.
  c.cb.assign(L, V3());
  for (int i = 0; i < L; ++i) {
    const i8* q = c.cba.data() + (size_t)i * 3;
    if (q[0] || q[1] || q[2]) { c.cb[i] = unit(V3(q[0], q[1], q[2])); continue; }
    if (i == c.seg0[i] || i + 1 == c.seg1[i]) continue;
    V3 b = c.ca[i] - c.ca[i - 1], e = c.ca[i + 1] - c.ca[i];
    c.cb[i] = unit(unit(b - e) * 0.79229f + unit(cross(b, e)) * 0.61015f);
  }
  // Local conformation of each CA quadruple against ideal helix and strand geometry.
  std::vector<float> cnt(L, 0);
  for (int i = 0; describe && i + 3 < L; ++i) {
    if (c.seg1[i] <= i + 3) continue;
    V3 b0 = c.ca[i + 1] - c.ca[i], b1 = c.ca[i + 2] - c.ca[i + 1], b2 = c.ca[i + 3] - c.ca[i + 2];
    float d3 = norm(c.ca[i + 3] - c.ca[i]), d2a = norm(c.ca[i + 2] - c.ca[i]), d2b = norm(c.ca[i + 3] - c.ca[i + 1]);
    float sn = dot(cross(unit(cross(b0, b1)), unit(cross(b1, b2))), unit(b1));
    float hh = kern(sq(d3 - 5.1f) + sq(d2a - 5.45f) + sq(d2b - 5.45f), 0.5f);
    float ee = kern(sq(d3 - 10.2f) / 4 + sq(d2a - 6.7f) + sq(d2b - 6.7f), 0.5f);
    for (int k = 0; k < 4; ++k) { c.hel[i + k] += hh; c.ext[i + k] += ee; c.chi[i + k] += sn; cnt[i + k] += 1; }
  }
  for (int i = 0; i < L; ++i) if (cnt[i] > 0) { c.hel[i] /= cnt[i]; c.ext[i] /= cnt[i]; c.chi[i] /= cnt[i]; }

  Grid g; g.build(c.s.data(), L, R_NB);
  c.nb.reserve((size_t)L * 48);
  for (int i = 0; i < L; ++i) {
    size_t b0 = c.nb.size();
    g.around(c.s[i], [&](int j) {
      if (std::abs(j - i) < 4 || c.nb.size() - b0 >= (size_t)NB_MAX) return;
      float d2 = norm2(c.s[j] - c.s[i]);
      if (d2 < R_NB * R_NB) c.nb.push_back({j, std::sqrt(d2)});
    });
    c.nbo[i + 1] = (i32)c.nb.size();
  }
  // The second frame axis points toward the surrounding mass; it ignores pleat and helix phase.
  std::vector<V3> raw(L);
  for (int i = 0; i < L; ++i) {
    V3 acc; float ws = 0, br = 0;
    for (int q = c.nbo[i]; q < c.nbo[i + 1]; ++q) {
      int j = c.nb[q].j; float d = c.nb[q].d, wgt = win(d * d, R_NB * R_NB);
      acc += (c.s[j] - c.s[i]) * (wgt / (d + 1e-3f)); ws += wgt;
      if (describe) br += bridge_w(c, i, j, d);
    }
    c.bur[i] = ws; c.brg[i] = br; raw[i] = acc;
  }
  for (int i = 0; i < L; ++i) {
    V3 acc = raw[i] * 2; float ws = 2 * c.bur[i];
    for (int k = 1; k <= 2; ++k) {
      if (i - k >= c.seg0[i]) { acc += raw[i - k]; ws += c.bur[i - k]; }
      if (i + k < c.seg1[i]) { acc += raw[i + k]; ws += c.bur[i + k]; }
    }
    V3 pr = acc - c.t[i] * dot(acc, c.t[i]);
    float m = norm(pr);
    c.n[i] = m > 1e-9f ? pr * (1 / m) : V3();
    float an = m / (ws + 1.0f);
    c.nw[i] = an * an / (an * an + 0.04f);
  }
  c.near.build(c.s, c.t, c.cb);
  c.nb.shrink_to_fit();
}

}  // namespace s3
