// Structure search: pairwise structural alignment and the evidence read off it.
#pragma once
#include "structure_descriptor.hpp"

namespace s3 {

// BLOSUM62 in alphabetical residue order.
static const float B62[21][21] = {
{4,0,-2,-1,-2,0,-2,-1,-1,-1,-1,-2,-1,-1,-1,1,0,0,-3,-2,0},
{0,9,-3,-4,-2,-3,-3,-1,-3,-1,-1,-3,-3,-3,-3,-1,-1,-1,-2,-2,0},
{-2,-3,6,2,-3,-1,-1,-3,-1,-4,-3,1,-1,0,-2,0,-1,-3,-4,-3,0},
{-1,-4,2,5,-3,-2,0,-3,1,-3,-2,0,-1,2,0,0,-1,-2,-3,-2,0},
{-2,-2,-3,-3,6,-3,-1,0,-3,0,0,-3,-4,-3,-3,-2,-2,-1,1,3,0},
{0,-3,-1,-2,-3,6,-2,-4,-2,-4,-3,0,-2,-2,-2,0,-2,-3,-2,-3,0},
{-2,-3,-1,0,-1,-2,8,-3,-1,-3,-2,1,-2,0,0,-1,-2,-3,-2,2,0},
{-1,-1,-3,-3,0,-4,-3,4,-3,2,1,-3,-3,-3,-3,-2,-1,3,-3,-1,0},
{-1,-3,-1,1,-3,-2,-1,-3,5,-2,-1,0,-1,1,2,0,-1,-2,-3,-2,0},
{-1,-1,-4,-3,0,-4,-3,2,-2,4,2,-3,-3,-2,-2,-2,-1,1,-2,-1,0},
{-1,-1,-3,-2,0,-3,-2,1,-1,2,5,-2,-2,0,-1,-1,-1,1,-1,-1,0},
{-2,-3,1,0,-3,0,1,-3,0,-3,-2,6,-2,0,0,1,0,-3,-4,-2,0},
{-1,-3,-1,-1,-4,-2,-2,-3,-1,-3,-2,-2,7,-1,-2,-1,-1,-2,-4,-3,0},
{-1,-3,0,2,-3,-2,0,-3,1,-2,0,0,-1,5,1,0,-1,-2,-2,-1,0},
{-1,-3,-2,0,-3,-2,0,-3,2,-2,-1,0,-2,1,5,-1,-1,-3,-3,-2,0},
{1,-1,0,0,-2,0,-1,-2,0,-2,-1,1,-1,0,-1,4,1,-2,-3,-2,0},
{0,-1,-1,-1,-2,-2,-2,-1,-1,-1,-1,0,-1,-1,-1,1,5,0,-2,-2,0},
{0,-1,-3,-2,-1,-3,-3,3,-2,1,1,-3,-2,-2,-3,-2,0,4,-3,-1,0},
{-3,-2,-4,-3,1,-2,-2,-3,-3,-2,-1,-4,-4,-2,-3,-3,-2,-3,11,2,0},
{-2,-2,-3,-2,3,-3,2,-1,-2,-1,-1,-2,-3,-1,-2,-2,-2,-1,2,7,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}};

// Fixed settings of the aligner.
struct AParams {
  float go = 3.0f, ge = 0.3f;   // gap costs of the seeding alignment (nats)
  float waa = 0.3f;             // weight of sequence log-odds in seeding
  int tok = 2;                  // residues per seeding token
  float tsc = 0.7f;             // tempering of token scores
  float d0 = 4.0f;              // superposition scale (A); support radius is 2*d0
  float gap3 = 0.6f, shift3 = 0.1f;
  int nseed = 2, niter = 4, nanch = 6;
  float tol = 1.0f;             // angular tolerance of contact agreement
};

constexpr int NCH = 4;  // 0 superposition, 1 the same for the mirror image, 2 contact excess, 3 sequence

struct Aln { std::vector<i32> a, b; std::vector<float> w; Pose P; float score = 0; };
struct Cell { i32 i, j, prev; float v, h; };

struct Work {
  std::vector<float> S, H, F, ta_, tb_, dg, dg2, w;
  std::vector<u8> T;
  std::vector<V3> pa, tan, cb;
  std::vector<i32> ma, mb, fw, lo, at; std::vector<float> val;
  std::vector<float> fwv;
  std::vector<Cell> cells; std::vector<i32> rowst;
};

// Substitution scores double-centred on the compositions of the two chains.
inline void comp_matrix(const Chain& A, const Chain& B, float M[21][21]) {
  float r[20], c[20], g = 0;
  for (int i = 0; i < 20; ++i) {
    r[i] = 0; c[i] = 0;
    for (int j = 0; j < 20; ++j) { r[i] += B62[i][j] * B.faa[j]; c[i] += B62[j][i] * A.faa[j]; }
    g += A.faa[i] * r[i];
  }
  for (int i = 0; i < 21; ++i) for (int j = 0; j < 21; ++j) M[i][j] = (i < 20 && j < 20) ? B62[i][j] - r[i] - c[j] + g : 0.f;
}

// Local alignment with affine gaps over a table of m rows. Row i covers columns [lo[i], lo[i] + w)
// of n, and lo never decreases; lo == nullptr means that the rows are complete.
inline void sw(const float* S, int m, int n, const i32* lo, int w, float go, float ge, Work& W, std::vector<i32>& ia, std::vector<i32>& ib, float& best) {
  const float NEG = -1e9f;
  W.H.assign((size_t)n + 1, 0); W.F.assign((size_t)n + 1, NEG); W.T.resize((size_t)m * w);
  best = 0; int bi = -1, bj = -1;
  float* H = W.H.data(); float* F = W.F.data();
  for (int i = 0; i < m; ++i) {
    int a = lo ? lo[i] : 0, z = std::min(n, a + w);
    // H[a] is the cell above and to the left. It is outside the band, and left over from an earlier row, unless the band moved.
    float diag = !lo || i == 0 || a > lo[i - 1] ? H[a] : 0.f, left = 0, e = NEG; const float* s = S + (size_t)i * w; u8* tr = W.T.data() + (size_t)i * w;
    for (int j = a; j < z; ++j) {
      float up = H[j + 1]; u8 fl = 0;
      float e1 = e - ge, e2 = left - go; if (e1 > e2) { e = e1; fl |= 4; } else e = e2;
      float f1 = F[j + 1] - ge, f2 = up - go, f; if (f1 > f2) { f = f1; fl |= 8; } else f = f2;
      F[j + 1] = f;
      float h = diag + s[j - a]; u8 st = 1;
      if (e > h) { h = e; st = 2; }
      if (f > h) { h = f; st = 3; }
      if (h <= 0) { h = 0; st = 0; }
      tr[j - a] = fl | st; diag = up; H[j + 1] = h; left = h;
      if (h > best) { best = h; bi = i; bj = j; }
    }
  }
  ia.clear(); ib.clear();
  int i = bi, j = bj, st = 1;
  while (i >= 0 && j >= 0) {
    int q = j - (lo ? lo[i] : 0); if (q < 0 || q >= w) break;
    u8 fl = W.T[(size_t)i * w + q];
    if (st == 1) { int s = fl & 3; if (!s) break; if (s == 1) { ia.push_back(i); ib.push_back(j); --i; --j; } else st = s; }
    else if (st == 2) { if (!(fl & 4)) st = 1; --j; }
    else { if (!(fl & 8)) st = 1; --i; }
  }
  std::reverse(ia.begin(), ia.end()); std::reverse(ib.begin(), ib.end());
}

inline V3 flip(V3 v, float mir) { v.x *= mir; return v; }

// Weighted superposition of A onto B; tangents enter as extra constraints.
inline Pose fit(const Chain& A, const Chain& B, const i32* ia, const i32* ib, const float* w, int k, float mir) {
  double ca[3] = {0}, cb[3] = {0}, ws = 0;
  for (int q = 0; q < k; ++q) {
    V3 a = flip(A.s[ia[q]], mir), b = B.s[ib[q]]; double ww = w ? w[q] : 1; ws += ww;
    ca[0] += ww * a.x; ca[1] += ww * a.y; ca[2] += ww * a.z; cb[0] += ww * b.x; cb[1] += ww * b.y; cb[2] += ww * b.z;
  }
  Pose R; if (ws <= 0) return R;
  for (int d = 0; d < 3; ++d) { ca[d] /= ws; cb[d] /= ws; }
  double M[9] = {0};
  for (int q = 0; q < k; ++q) {
    V3 a = flip(A.s[ia[q]], mir), b = B.s[ib[q]]; double ww = w ? w[q] : 1;
    V3 ta = flip(A.t[ia[q]], mir), tb = B.t[ib[q]];
    double x[3] = {a.x - ca[0], a.y - ca[1], a.z - ca[2]}, y[3] = {b.x - cb[0], b.y - cb[1], b.z - cb[2]};
    double u[3] = {ta.x, ta.y, ta.z}, v[3] = {tb.x, tb.y, tb.z};
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) M[r * 3 + c] += ww * (x[r] * y[c] + 4.0 * u[r] * v[c]);
  }
  rot_from_cov(M, R.R);
  R.t = V3((float)cb[0], (float)cb[1], (float)cb[2]) - R.rot(V3((float)ca[0], (float)ca[1], (float)ca[2]));
  return R;
}

// Oriented match: compact distance kernel times squared half-cosine of the tangents.
inline float omatch(float d2, float s2, float ct) {
  float u = 1.0f - d2 / (4.0f * s2);
  if (u <= 0) return 0.f;
  float o = 0.5f + 0.5f * ct;
  return u * u * o * o;
}

inline void apply(const Chain& A, const Pose& P, Work& W, float mir) {
  W.pa.resize(A.L); W.tan.resize(A.L); W.cb.resize(A.L);
  for (int i = 0; i < A.L; ++i) { W.pa[i] = P(flip(A.s[i], mir)); W.tan[i] = P.rot(flip(A.t[i], mir)); W.cb[i] = P.rot(flip(A.cb[i], mir)); }
}

constexpr int CELL_MAX = 128;  // partners of one residue within 2*d0; only collapsed coordinates exceed it

// Exact sparse chaining over residue pairs that are close under the current pose.
// Objective: sum of (match - shift) minus a fixed cost for every gap.
inline float chain_dp(const Chain& B, Work& W, float s2, const AParams& p, Aln& out) {
  int m = (int)W.pa.size();
  W.cells.clear(); W.rowst.resize(m + 1); W.rowst[0] = 0;
  const float R2 = 4 * s2, invR2 = 1.f / R2;
  // Beyond this distance even perfectly aligned directions leave the match below the shift.
  const float reach = std::sqrt(R2 * (1 - std::sqrt(p.shift3)));
  if ((int)W.at.size() < B.L) { W.at.resize(B.L); W.val.resize(B.L); }
  int lo = B.L, hi = 0;
  for (int i = 0; i < m; ++i) {
    const size_t c0 = W.cells.size(); const auto run = B.near.run(W.pa[i].x, reach);
    const int k = std::min(CELL_MAX, match_row(B.near, run.first, run.second, {W.pa[i], W.tan[i], W.cb[i], invR2, p.shift3}, W.at.data(), W.val.data()));
    for (int q = 0; q < k; ++q) { int j = B.near.idx[W.at[q]]; W.cells.push_back({i, j, -1, W.val[q], 0}); lo = std::min(lo, j); hi = std::max(hi, j); }
    std::sort(W.cells.begin() + (std::ptrdiff_t)c0, W.cells.end(), [](const Cell& x, const Cell& y) { return x.j < y.j; });
    W.rowst[i + 1] = (i32)W.cells.size();
  }
  out.a.clear(); out.b.clear();
  if (W.cells.empty()) return 0;
  int w = hi - lo + 1;
  // FV[q]: best chain so far that ends before column lo + q. It never decreases with q, so an update stops early.
  W.fw.assign(w + 1, -1); W.fwv.assign(w + 1, 0.f);
  float best = 0; int bc = -1; Cell* C = W.cells.data(); float* FV = W.fwv.data(); i32* FI = W.fw.data();
  for (int i = 0; i < m; ++i) {
    int c0 = W.rowst[i], c1 = W.rowst[i + 1];
    if (c0 == c1) continue;
    int q0 = i > 0 ? W.rowst[i - 1] : 0, q1 = i > 0 ? c0 : 0;
    for (int c = c0; c < c1; ++c) {
      int j = C[c].j; float h = FV[j - lo] - p.gap3; int pv = FI[j - lo];
      if (h <= 0) { h = 0; pv = -1; }
      while (q0 < q1 && C[q0].j < j - 1) ++q0;
      if (q0 < q1 && C[q0].j == j - 1 && C[q0].h > h) { h = C[q0].h; pv = q0; }
      C[c].h = h + C[c].v; C[c].prev = pv;
      if (C[c].h > best) { best = C[c].h; bc = c; }
    }
    for (int c = c0; c < c1; ++c)
      for (int q = C[c].j - lo + 1; q <= w && C[c].h > FV[q]; ++q) { FV[q] = C[c].h; FI[q] = c; }
  }
  for (int c = bc; c >= 0; c = C[c].prev) { out.a.push_back(C[c].i); out.b.push_back(C[c].j); }
  std::reverse(out.a.begin(), out.a.end()); std::reverse(out.b.begin(), out.b.end());
  return best;
}

inline Pose refit(const Chain& A, const Chain& B, const std::vector<i32>& ia, const std::vector<i32>& ib, float s2, float mir, Pose P, int it, std::vector<float>& w) {
  int k = (int)ia.size(); w.resize(k);
  for (int r = 0; r < it; ++r) {
    float sc = r == 0 ? 4 * s2 : s2;
    for (int q = 0; q < k; ++q) {
      float g = omatch(norm2(P(flip(A.s[ia[q]], mir)) - B.s[ib[q]]), sc, dot(P.rot(flip(A.t[ia[q]], mir)), B.t[ib[q]]));
      w[q] = g * g + 1e-4f;
    }
    P = fit(A, B, ia.data(), ib.data(), w.data(), k, mir);
  }
  return P;
}

// Alternate assignment and superposition until the score stops improving.
inline Aln refine(const Chain& A, const Chain& B, Pose P, const AParams& p, Work& W, float mir, int niter, float wide = 2.f) {
  Aln best, cur; best.P = P;
  float s2 = p.d0 * p.d0;
  for (int it = 0; it < niter; ++it) {
    apply(A, P, W, mir);
    float sc = it == 0 ? wide * s2 : s2;
    cur.score = chain_dp(B, W, sc, p, cur); cur.P = P;
    int k = (int)cur.a.size(); if (k < 4) break;
    cur.w.resize(k);
    for (int q = 0; q < k; ++q) cur.w[q] = omatch(norm2(W.pa[cur.a[q]] - B.s[cur.b[q]]), sc, dot(W.tan[cur.a[q]], B.t[cur.b[q]]));
    if (it > 0 || wide == 1.f) {
      bool stop = cur.score <= best.score * 1.01f;
      if (cur.score > best.score) best = cur;
      if (stop) break;
    }
    if (it + 1 == niter) break;
    W.w.resize(k); for (int q = 0; q < k; ++q) W.w[q] = cur.w[q] * cur.w[q] + 1e-4f;
    P = fit(A, B, cur.a.data(), cur.b.data(), W.w.data(), k, mir);
  }
  return best;
}

constexpr int DOMAIN_SPAN = 300;  // longest stretch expected to move as one body

// Best match of a position and tangent among entries [a, b) of a sweep, side chains left out.
S3_BODY float best_match_body(const Sweep& S, int a, int b, const V3& p, const V3& t, float inv) {
  const float *X = S.v[0].data(), *Y = S.v[1].data(), *Z = S.v[2].data(), *TX = S.v[3].data(), *TY = S.v[4].data(), *TZ = S.v[5].data();
  float m[8] = {0}, w[8]; 
  for (int q = a; q < b; q += 8) {
    const int e = std::min(8, b - q); for (int r = e; r < 8; ++r) w[r] = 0;
    auto one = [&](int r) {
      float dx = p.x - X[q + r], dy = p.y - Y[q + r], dz = p.z - Z[q + r], u = 1.0f - (dx * dx + dy * dy + dz * dz) * inv, o = 0.5f + 0.5f * (t.x * TX[q + r] + t.y * TY[q + r] + t.z * TZ[q + r]);
      w[r] = (u > 0 ? u * u : 0.f) * (o * o);
    };
    if (e == 8) for (int r = 0; r < 8; ++r) one(r); else for (int r = 0; r < e; ++r) one(r);
    for (int r = 0; r < 8; ++r) m[r] = w[r] > m[r] ? w[r] : m[r];
  }
  return *std::max_element(m, m + 8);
}
S3_WIDE(float, best_match, (const Sweep& S, int a, int b, const V3& p, const V3& t, float inv), (S, a, b, p, t, inv))

// Fast estimate of a pose: best match of evenly spaced residues.
inline float quick(const Chain& A, const Chain& B, const Pose& P, float s2, float mir) {
  int step = std::max(2, std::min(A.L, DOMAIN_SPAN) / 32); float tot = 0, R = 2 * std::sqrt(s2), inv = 1 / (4 * s2);
  for (int i = step / 2; i < A.L; i += step) {
    V3 a = P(flip(A.s[i], mir)); const auto run = B.near.run(a.x, R);
    tot += best_match(B.near, run.first, run.second, a, P.rot(flip(A.t[i], mir)), inv);
  }
  return tot;
}

// Excess of contact agreement over its mirror image. For each contact (i,k) of A whose partners
// (j,l) exist in B, compare distance, tangent geometry, the chiral triple product and the signed
// placement in the core-facing frame. No global superposition enters, so bending is tolerated.
inline double contact_excess(const Chain& A, const Chain& B, const std::vector<i32>& map, const std::vector<i32>& idx, float tol) {
  const float R2 = R_NB * R_NB; double e = 0;
  for (int i : idx) {
    int j = map[i];
    V3 ti = A.t[i], tj = B.t[j], ni = A.n[i], nj = B.n[j], ba = cross(ti, ni), bb = cross(tj, nj);
    float fw = A.nw[i] * B.nw[j];
    for (int q = A.nbo[i]; q < A.nbo[i + 1]; ++q) {
      int k = A.nb[q].j, l = map[k]; if (l < 0) continue;
      float d = A.nb[q].d, sa = (float)std::abs(k - i);
      float w = (1 - sq(d * d / R2)) * (sa * sa / (sa * sa + 144.f));
      V3 ua = (A.s[k] - A.s[i]) * (1 / (d + 1e-3f));
      V3 vb = B.s[l] - B.s[j]; float db = norm(vb); V3 ub = vb * (1 / (db + 1e-3f));
      float kd = kern(sq(d - db), sq(0.1f * (d + db) + 0.5f));
      V3 tk = A.t[k], tl = B.t[l];
      float xa = dot(cross(ti, tk), ua), xb = dot(cross(tj, tl), ub);
      float la = dot(ua, ba), lb = dot(ub, bb);
      float base = sq(dot(ti, ua) - dot(tj, ub)) + sq(dot(tk, ua) - dot(tl, ub)) + sq(dot(ti, tk) - dot(tj, tl)) + fw * sq(dot(ua, ni) - dot(ub, nj));
      e += w * kd * (kern(base + sq(xa - xb) + fw * sq(la - lb), tol) - kern(base + sq(xa + xb) + fw * sq(la + lb), tol));
    }
  }
  return e;
}

// Cells of the seeding table. Above it the pair is first seeded with coarser tokens, then again with
// fine tokens in a band around the coarse path, so memory stays bounded at every chain length.
constexpr i64 SEED_CELLS = 1 << 22;
constexpr int BAND = 64;             // half-width of that band, in fine tokens

inline void tokens(const Chain& C, int st, std::vector<float>& o) {
  int k = (C.L + st - 1) / st; o.assign((size_t)k * (ND + 1), 0.f);
  float inv = 1.f / (DQ * st);
  for (int i = 0; i < C.L; ++i) {
    float* r = &o[(size_t)(i / st) * (ND + 1)]; const i8* d = &C.desc[(size_t)i * ND];
    for (int z = 0; z < ND; ++z) r[z] += d[z] * inv;
    r[ND] += C.bias[i] / st;
  }
}

S3_BODY void token_row_body(const float* x, const float* tb, int a, int z, float st, float* row) {
  for (int j = a; j < z; ++j) { const float* y = tb + (size_t)j * (ND + 1); row[j - a] = (x[ND] + y[ND] + dotn<ND>(x, y)) * st; }
}
S3_WIDE(void, token_row, (const float* x, const float* tb, int a, int z, float st, float* row), (x, tb, a, z, st, row))

// Token-by-token scores, in full or in a band.
inline void seed_table(const Chain& A, const Chain& B, const float M[21][21], const AParams& p, int st, const i32* lo, int w, Work& W, int& m, int& n) {
  tokens(A, st, W.ta_); tokens(B, st, W.tb_);
  m = (int)W.ta_.size() / (ND + 1); n = (int)W.tb_.size() / (ND + 1);
  if (!lo) w = n;
  W.S.assign((size_t)m * w, 0.f);
  for (int i = 0; i < m; ++i) {
    const float* x = &W.ta_[(size_t)i * (ND + 1)]; int a = lo ? lo[i] : 0, z = std::min(n, a + w);
    float* row = W.S.data() + (size_t)i * w;
    token_row(x, W.tb_.data(), a, z, (float)st, row);
    for (int o = 0; o < st && i * st + o < A.L; ++o) {
      const float* mr = M[A.aa[i * st + o]];
      int lim = std::min(z, (B.L - o + st - 1) / st);
      for (int j = a; j < lim; ++j) row[j - a] += p.waa * mr[B.aa[j * st + o]];
    }
    for (int j = a; j < z; ++j) row[j - a] *= p.tsc;
  }
}

struct Cand { float q; Pose P; };   // a superposition and its quick estimate

// Seeding: local alignment of descriptor tokens, then superpositions from all of it, from windows of it, and
// from the strongest ungapped fragments.
inline void seed_poses(const Chain& A, const Chain& B, const float M[21][21], const AParams& p, Work& W, std::vector<Cand>& cands) {
  const int st = p.tok; int m, n; float s1;
  std::vector<i32> xa, xb, ia, ib;
  bool whole = (i64)(A.L / st + 1) * (B.L / st + 1) <= SEED_CELLS;
  if (whole) {
    seed_table(A, B, M, p, st, nullptr, 0, W, m, n);
    sw(W.S.data(), m, n, nullptr, n, p.go, p.ge * st, W, xa, xb, s1);
  } else {
    int cs = (int)std::ceil(std::sqrt((double)A.L * B.L / (double)SEED_CELLS)) + 1, half = BAND + cs / st;
    seed_table(A, B, M, p, cs, nullptr, 0, W, m, n);
    sw(W.S.data(), m, n, nullptr, n, p.go, p.ge * cs, W, xa, xb, s1);
    if (xa.empty()) return;
    // centre of the band in every fine row: on the coarse path, continued along its end diagonals
    m = (A.L + st - 1) / st; n = (B.L + st - 1) / st; W.lo.resize(m); size_t q = 0;
    for (int i = 0; i < m; ++i) {
      int r = i * st; while (q + 1 < xa.size() && xa[q + 1] * cs <= r) ++q;
      W.lo[i] = std::max(0, std::min(n - 1, (xb[q] * cs + (r - xa[q] * cs)) / st - half));
    }
    for (int i = 1; i < m; ++i) W.lo[i] = std::max(W.lo[i], W.lo[i - 1]);
    seed_table(A, B, M, p, st, W.lo.data(), 2 * half, W, m, n);
    sw(W.S.data(), m, n, W.lo.data(), 2 * half, p.go, p.ge * st, W, xa, xb, s1);
  }
  for (size_t q = 0; q < xa.size(); ++q)
    for (int o = 0; o < st; ++o) { int i = xa[q] * st + o, j = xb[q] * st + o; if (i < A.L && j < B.L) { ia.push_back(i); ib.push_back(j); } }

  const float s2 = p.d0 * p.d0; const int k = (int)ia.size();
  auto add = [&](const Pose& P) { cands.push_back({quick(A, B, P, s2, 1.f), P}); };
  if (k >= 6) {
    add(refit(A, B, ia, ib, s2, 1.f, fit(A, B, ia.data(), ib.data(), nullptr, k, 1.f), 4, W.w));
    int wn = std::max(12, std::min(k / 3, DOMAIN_SPAN));
    if (k > wn + 6) for (int s = 0; s + wn <= k; s += std::max(6, wn / 2))
      add(refit(A, B, ia, ib, s2, 1.f, fit(A, B, ia.data() + s, ib.data() + s, nullptr, wn, 1.f), 2, W.w));
  }
  if (whole && p.nanch > 0) {  // strongest ungapped fragment in each stretch of A
    int H = std::max(2, 6 / st), blk = std::max(2, m / p.nanch);
    W.dg.assign(n + 1, 0.f); W.dg2.assign(n + 1, 0.f);
    float cv = -1e9f; int ci = -1, cj = -1;
    for (int i = 0; i < m; ++i) {
      const float* s = &W.S[(size_t)i * n];
      for (int j = 0; j < n; ++j) {
        float v = s[j] + W.dg[j];
        if (i >= H && j >= H) v -= W.S[(size_t)(i - H) * n + (j - H)];
        W.dg2[j + 1] = v;
        if (v > cv && i >= H / 2 && j >= H / 2) { cv = v; ci = i - H / 2; cj = j - H / 2; }
      }
      W.dg.swap(W.dg2);
      if ((i + 1) % blk == 0 || i == m - 1) {
        if (ci >= 0) {
          xa.clear(); xb.clear();
          for (int o = -8; o <= 8; ++o) { int u = ci * st + o, v = cj * st + o; if (u >= 0 && u < A.L && v >= 0 && v < B.L) { xa.push_back(u); xb.push_back(v); } }
          if (xa.size() >= 6) add(fit(A, B, xa.data(), xb.data(), nullptr, (int)xa.size(), 1.f));
        }
        cv = -1e9f; ci = cj = -1;
      }
    }
  }
}

// Align A with B. out receives the NCH evidence values. With a known correspondence (from a near copy of one of
// the chains) the seeding stage is skipped and that correspondence is refined.
inline Aln align_pair(const Chain& A, const Chain& B, const AParams& p, Work& W, float* out, const Aln* known = nullptr) {
  std::fill(out, out + NCH, 0.f);
  Aln best;
  if (A.L < 8 || B.L < 8) return best;
  float M[21][21]; comp_matrix(A, B, M);
  const float s2 = p.d0 * p.d0; std::vector<Cand> cands;
  if (!known) seed_poses(A, B, M, p, W, cands);
  else if ((int)known->a.size() >= 6) cands.push_back({0.f, refit(A, B, known->a, known->b, s2, 1.f, fit(A, B, known->a.data(), known->b.data(), nullptr, (int)known->a.size(), 1.f), 4, W.w)});
  std::stable_sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.q > y.q; });
  std::vector<Pose> used; V3 ctr = A.s[A.L / 2];
  for (auto& c : cands) {
    if ((int)used.size() >= p.nseed) break;
    bool dup = false;
    for (auto& u : used) {
      float tr = 0; for (int z = 0; z < 9; ++z) tr += u.R[z] * c.P.R[z];
      if (tr > 2.8f && norm(u(ctr) - c.P(ctr)) < p.d0) { dup = true; break; }
    }
    if (dup) continue;
    used.push_back(c.P);
    Aln R = refine(A, B, c.P, p, W, 1.f, p.niter);
    if (R.score > best.score) best = std::move(R);
  }
  int K = (int)best.a.size();
  if (K < 6) return Aln();
  out[0] = best.score;

  // Control: the same correspondence superposed with the mirror image of A.
  Pose bm = refit(A, B, best.a, best.b, s2, -1.f, fit(A, B, best.a.data(), best.b.data(), nullptr, K, -1.f), 4, W.w);
  out[1] = refine(A, B, bm, p, W, -1.f, 2, 1.f).score;

  W.ma.assign(A.L, -1); W.mb.assign(B.L, -1);
  double aa = 0, aa2 = 0;
  for (int q = 0; q < K; ++q) {
    int i = best.a[q], j = best.b[q]; float w = best.w[q];
    aa += w * M[A.aa[i]][B.aa[j]]; aa2 += w * w; W.ma[i] = j; W.mb[j] = i;
  }
  out[2] = (float)(0.5 * (contact_excess(A, B, W.ma, best.a, p.tol) + contact_excess(B, A, W.mb, best.b, p.tol)));
  out[3] = (float)(aa / std::sqrt(aa2 + 10.0));
  return best;
}

}  // namespace s3
