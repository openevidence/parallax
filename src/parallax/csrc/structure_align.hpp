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
struct PM { float h; i32 c; };   // best chain score and the cell that holds it
struct Work {
  int m_ = 0, pc_ = 0; std::vector<float> ap_; std::vector<PM> dg_, fm_; std::vector<i32> dgr_;
  std::vector<float> S, H, F, ta_, tb_, dg, dg2, w;
  std::vector<u8> T;
  std::vector<i32> lo, rowst, cj, cp; std::vector<float> cv, ch, qp;
  std::vector<i16> ia_, ib_; std::vector<float> ba_, bb_, qa, qb, swb, zero_, R_, G_, dd_; std::vector<i32> seen_, ik_, ii_;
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
  double ca[3] = {0}, cb[3] = {0}, ws = 0, M[9] = {0};
  const V3 *As = A.s.data(), *Bs = B.s.data(), *At = A.t.data(), *Bt = B.t.data();
  for (int q = 0; q < k; ++q) {
    const V3 &a = As[ia[q]], &b = Bs[ib[q]], &ta = At[ia[q]], &tb = Bt[ib[q]]; const double ww = w ? w[q] : 1; ws += ww;
    const double x0 = ww * a.x, x1 = ww * a.y, x2 = ww * a.z, y0 = b.x, y1 = b.y, y2 = b.z;
    ca[0] += x0; ca[1] += x1; ca[2] += x2; cb[0] += ww * y0; cb[1] += ww * y1; cb[2] += ww * y2;
    const double w4 = 4.0 * ww, u0 = w4 * ta.x, u1 = w4 * ta.y, u2 = w4 * ta.z, v0 = tb.x, v1 = tb.y, v2 = tb.z;
    M[0] += x0 * y0 + u0 * v0; M[1] += x0 * y1 + u0 * v1; M[2] += x0 * y2 + u0 * v2;
    M[3] += x1 * y0 + u1 * v0; M[4] += x1 * y1 + u1 * v1; M[5] += x1 * y2 + u1 * v2;
    M[6] += x2 * y0 + u2 * v0; M[7] += x2 * y1 + u2 * v1; M[8] += x2 * y2 + u2 * v2;
  }
  Pose R; if (ws <= 0) return R;
  for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) M[r * 3 + c] -= ca[r] * cb[c] / ws;
  for (int d = 0; d < 3; ++d) { ca[d] /= ws; cb[d] /= ws; M[d] *= mir; }
  ca[0] *= mir;
  rot_fast(M, R.R);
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
  const int pc = (A.L + 15) / 16 * 16; W.m_ = A.L; W.pc_ = pc; W.ap_.resize((size_t)pc * 9); float* o = W.ap_.data(); const float* R = P.R;
  const V3* src[3] = {A.s.data(), A.t.data(), A.cb.data()};
  for (int k = 0; k < 3; ++k) {
    const float tx = k ? 0 : P.t.x, ty = k ? 0 : P.t.y, tz = k ? 0 : P.t.z, r0 = R[0] * mir, r3 = R[3] * mir, r6 = R[6] * mir;
    float *x = o + 3 * k * pc, *y = x + pc, *z = y + pc; const V3* s = src[k];
    for (int i = 0; i < A.L; ++i) { const V3 v = s[i]; x[i] = r0 * v.x + R[1] * v.y + R[2] * v.z + tx; y[i] = r3 * v.x + R[4] * v.y + R[5] * v.z + ty; z[i] = r6 * v.x + R[7] * v.y + R[8] * v.z + tz; }
  }
}

constexpr int CELL_MAX = 128;  // partners of one residue within 2*d0; only collapsed coordinates exceed it

// Exact sparse chaining over residue pairs that are close under the current pose.
// Objective: sum of (match - shift) minus a fixed cost for every gap.
inline float chain_dp(const Chain& B, Work& W, float s2, const AParams& p, Aln& out) {
  const int m = W.m_, pc = W.pc_;
  const float R2 = 4 * s2, invR2 = 1.f / R2;
  const float reach = std::sqrt(R2 * (1 - std::sqrt(p.shift3))), rr = reach * reach * 1.001f + 1e-3f;
  const Blocks& K = B.blk;
  W.rowst.resize(m + 1); W.rowst[0] = 0;
  if (W.cj.size() < (size_t)B.L + 4096) { W.cj.resize((size_t)B.L + 8 * (size_t)m + 4096); W.cv.resize(W.cj.size()); }
  for (int s = 0; s < m;) {
    s = S3_CALL(cells, K.col.data(), K.cap, K.idx.data(), K.box.data(), K.nb, K.bcap, W.ap_.data(), pc, m, s, invR2, p.shift3, rr, B.L, CELL_MAX, W.cj.data(), W.cv.data(), W.rowst.data(), (int)W.cj.size());
    if (s < m) { W.cj.resize(2 * W.cj.size() + B.L); W.cv.resize(W.cj.size()); }
  }
  const int n = W.rowst[m];
  out.a.clear(); out.b.clear();
  if (!n) return 0;
  i32* J = W.cj.data(); float* Vv = W.cv.data(); const i32* RS = W.rowst.data();
  if ((int)W.cp.size() < n) { W.cp.resize(2 * n); W.ch.resize(2 * n); }
  i32* P = W.cp.data(); float* H = W.ch.data();
  float best = 0; int bc = -1; const float gap = p.gap3; const int L = B.L;
  if ((int)W.dg_.size() < L + 2) { W.dg_.assign(L + 2, PM{0, -1}); W.dgr_.assign(L + 2, -2); }
  PM* D = W.dg_.data() + 1; i32* DR = W.dgr_.data() + 1;
  // Prefix maxima in two levels: T[q] over the cells of q's bucket of 16 before q, BK[b] over the buckets before b.
  constexpr int SH = 4; const int nbk = (L >> SH) + 1;
  W.fm_.assign((size_t)(nbk << SH) + nbk + 1, PM{0, -1}); PM* T = W.fm_.data(); PM* BK = T + (nbk << SH);
  for (int i = 0; i < m; ++i) {
    const int c0 = RS[i], c1 = RS[i + 1];
    for (int c = c0; c < c1; ++c) {
      const int j = J[c]; PM b = BK[j >> SH]; if (T[j].h > b.h) b = T[j];
      float h = b.h - gap; int pv = b.c; if (h <= 0) { h = 0; pv = -1; }
      if (DR[j - 1] == i - 1 && D[j - 1].h > h) { h = D[j - 1].h; pv = D[j - 1].c; }
      h += Vv[c]; H[c] = h; P[c] = pv;
      if (h > best) { best = h; bc = c; }
    }
    for (int c = c0; c < c1; ++c) {
      const int j = J[c]; const float h = H[c]; D[j] = {h, c}; DR[j] = i;
      const int q = j + 1, b = q >> SH, e = (b + 1) << SH;
      if (h <= BK[b].h) continue;
      int r = q; for (; r < e && h > T[r].h; ++r) T[r] = {h, c};
      if (r == e) for (int z = b + 1; z < nbk && h > BK[z].h; ++z) BK[z] = {h, c};
    }
  }
  for (int c = 0; c < n; ++c) DR[J[c]] = -2;
  int len = 0; for (int c = bc; c >= 0; c = P[c]) ++len;
  out.a.resize(len); out.b.resize(len);
  for (int c = bc, r = m - 1, z = len - 1; c >= 0; c = P[c], --z) { while (RS[r] > c) --r; out.a[z] = r; out.b[z] = J[c]; }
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
    const float* o = W.ap_.data(); const int pc = W.pc_;
    for (int q = 0; q < k; ++q) { int i = cur.a[q]; cur.w[q] = omatch(norm2(V3(o[i], o[pc + i], o[2 * pc + i]) - B.s[cur.b[q]]), sc, dot(V3(o[3 * pc + i], o[4 * pc + i], o[5 * pc + i]), B.t[cur.b[q]])); }
    if (it > 0 || wide == 1.f) {
      bool stop = cur.score <= best.score * 1.01f;
      if (cur.score > best.score) { std::swap(best, cur); if (stop || it + 1 == niter) break; W.w.resize(k); for (int q = 0; q < k; ++q) W.w[q] = best.w[q] * best.w[q] + 1e-4f; P = fit(A, B, best.a.data(), best.b.data(), W.w.data(), k, mir); continue; }
      if (stop) break;
    }
    if (it + 1 == niter) break;
    W.w.resize(k); for (int q = 0; q < k; ++q) W.w[q] = cur.w[q] * cur.w[q] + 1e-4f;
    P = fit(A, B, cur.a.data(), cur.b.data(), W.w.data(), k, mir);
  }
  return best;
}

constexpr int DOMAIN_SPAN = 300;  // longest stretch expected to move as one body

// Fast estimate of a pose: best match of evenly spaced residues.
inline float quick(const Chain& A, const Chain& B, const Pose& P, float s2, float mir, Work& W) {
  int step = std::max(2, std::min(A.L, DOMAIN_SPAN) / 32); float R = 2 * std::sqrt(s2), inv = 1 / (4 * s2);
  int np = A.L > step / 2 ? (A.L - step / 2 + step - 1) / step : 0;
  W.qp.resize((size_t)np * 6); float* q = W.qp.data();
  for (int i = step / 2, k = 0; i < A.L; i += step, ++k) {
    V3 a = P(flip(A.s[i], mir)), t = P.rot(flip(A.t[i], mir));
    q[k] = a.x; q[np + k] = a.y; q[2 * np + k] = a.z; q[3 * np + k] = t.x; q[4 * np + k] = t.y; q[5 * np + k] = t.z;
  }
  const Blocks& K = B.blk;
  return S3_CALL(quick, K.col.data(), K.cap, K.box.data(), K.nb, K.bcap, q, np, np, inv, R * R * 1.001f + 1e-3f);
}
// Excess of contact agreement over its mirror image. For each pair of aligned residues that are in contact in
// either chain, compare distance, tangent geometry, the chiral triple product and the signed placement in the
// core-facing frame of each end. No global superposition enters, so bending is tolerated.
inline double contact_excess(const Chain& A, const Chain& B, const Aln& al, Work& W, float tol) {
  const int K = (int)al.a.size(), cap = (K + 31) / 16 * 16; const float R2 = R_NB * R_NB;
  W.G_.resize((size_t)cap * 28); float* G = W.G_.data();
  auto put = [&](int c, int q, const V3& v) { float* g = G + (size_t)c * cap + q; g[0] = v.x; g[cap] = v.y; g[2 * cap] = v.z; };
  for (int q = 0; q < K; ++q) {
    int i = al.a[q], j = al.b[q];
    put(0, q, A.s[i]); put(3, q, A.t[i]); put(6, q, B.s[j]); put(9, q, B.t[j]);
    put(12, q, A.n[i]); put(15, q, cross(A.t[i], A.n[i])); put(18, q, B.n[j]); put(21, q, cross(B.t[j], B.n[j]));
    G[24 * (size_t)cap + q] = A.nw[i]; G[25 * (size_t)cap + q] = B.nw[j]; G[26 * (size_t)cap + q] = (float)i; G[27 * (size_t)cap + q] = (float)j;
  }
  for (int q = K; q < cap; ++q) for (int c = 0; c < 28; ++c) G[(size_t)c * cap + q] = c >= 26 ? -1e9f : 0.f;
  // bounding boxes of blocks of 16 in both chains
  const int nb = (K + 15) / 16; W.dd_.resize((size_t)nb * 12); float* bx = W.dd_.data();
  for (int b = 0; b < nb; ++b) for (int c = 0; c < 6; ++c) {
    const float* g = G + (size_t)(c < 3 ? c : c + 3) * cap; float lo = 3e38f, hi = -3e38f;
    for (int q = b * 16; q < std::min(K, b * 16 + 16); ++q) { lo = std::min(lo, g[q]); hi = std::max(hi, g[q]); }
    bx[b * 12 + c] = lo; bx[b * 12 + 6 + c] = hi;
  }
  constexpr int BUF = 1 << 14; W.ii_.resize(BUF); W.ik_.resize(BUF); int cnt = 0; float acc[16] = {0};
  for (int q = 0; q + 1 < K; ++q) {
    const V3 &p = A.s[al.a[q]], &s = B.s[al.b[q]]; const float x[6] = {p.x, p.y, p.z, s.x, s.y, s.z};
    for (int b = (q + 1) / 16; b < nb; ++b) {
      const float* B_ = bx + b * 12; float d[2] = {0, 0};
      for (int c = 0; c < 6; ++c) { float g = std::max(std::max(B_[c] - x[c], x[c] - B_[6 + c]), 0.f); d[c / 3] += g * g; }
      if (d[0] < R2 * 1.001f || d[1] < R2 * 1.001f) {
        W.ii_[cnt] = q; W.ik_[cnt++] = b * 16;
        if (cnt == BUF) { S3_CALL(contact, G, cap, W.ii_.data(), W.ik_.data(), cnt, tol, R2, acc); cnt = 0; }
      }
    }
  }
  S3_CALL(contact, G, cap, W.ii_.data(), W.ik_.data(), cnt, tol, R2, acc);
  double e = 0; for (int r = 0; r < 16; ++r) e += acc[r];
  return 0.5 * e;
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

// Sums of the integer descriptors of each token.
inline int itokens(const Chain& C, int st, std::vector<i16>& o, std::vector<float>& bias, int cap, bool cols) {
  int k = (C.L + st - 1) / st; float inv = 1.f / st;
  bias.assign((size_t)cap, 0.f);
  o.assign((size_t)cap * ND, 0);
  for (int t = 0; t < k; ++t) {
    i32 acc[ND] = {0}; float b = 0;
    for (int i = t * st; i < std::min(C.L, t * st + st); ++i) { const i8* d = &C.desc[(size_t)i * ND]; for (int z = 0; z < ND; ++z) acc[z] += d[z]; b += C.bias[i] * inv; }
    bias[t] = b;
    if (cols) for (int z = 0; z < ND; ++z) o[(size_t)(z >> 1) * 2 * cap + 2 * t + (z & 1)] = (i16)acc[z];
    else for (int z = 0; z < ND; ++z) o[(size_t)t * ND + z] = (i16)acc[z];
  }
  return k;
}

// Full seeding table for two residues a token, written along anti-diagonals: cell (i, j) at (i + j) * pitch + i.
inline void seed_table2(const Chain& A, const Chain& B, const float M[21][21], const AParams& p, Work& W, int& m, int& n, i64& pitch) {
  const int st = 2;
  m = (A.L + 1) / 2; n = (B.L + 1) / 2; int cap = (n + 15) / 16 * 16;
  itokens(A, st, W.ia_, W.ba_, m, false); itokens(B, st, W.ib_, W.bb_, cap, true);
  pitch = m + 16;
  size_t tot = (size_t)(m + n) * pitch + 64;
  W.S.assign(tot, -1e30f); W.R_.resize((size_t)m * cap);
  W.qa.resize((size_t)42 * cap); W.seen_.assign(42, 0); W.qb.resize(cap + 16);
  auto seqrow = [&](int a, int o) -> const float* {
    float* r = W.qa.data() + (size_t)(o * 21 + a) * cap;
    if (!W.seen_[o * 21 + a]) { W.seen_[o * 21 + a] = 1; const float* mr = M[a]; for (int j = 0; j < cap; ++j) r[j] = j * 2 + o < B.L ? p.waa * mr[B.aa[j * 2 + o]] : 0.f; }
    return r;
  };
  if ((int)W.zero_.size() < cap) W.zero_.assign(cap, 0.f);
  const float sc = 1.f / (DQ * DQ * st * st);
  for (int i = 0; i < m; ++i) {
    float* row = W.R_.data() + (size_t)i * cap;
    const float* q0 = seqrow(A.aa[2 * i], 0); const float* q1 = 2 * i + 1 < A.L ? seqrow(A.aa[2 * i + 1], 1) : W.zero_.data();
    S3_CALL(seedrow, W.ia_.data() + (size_t)i * ND, W.ib_.data(), 2 * cap, W.bb_.data(), W.ba_[i], sc, (float)st, q0, q1, p.tsc, n, row);
    float* dst = W.S.data() + (size_t)i * pitch + i;
    for (int j = 0; j < n; ++j) dst[(size_t)j * pitch] = row[j];
  }
}

inline void sw2(int m, int n, i64 pitch, float go, float ge, Work& W, std::vector<i32>& ia, std::vector<i32>& ib, float& best) {
  int len = m + 64; W.swb.resize((size_t)len * 7); W.T.resize(W.S.size());
  int i, j; best = S3_CALL(swfull, W.S.data(), W.T.data(), pitch, m, n, W.swb.data(), len, go, ge, &i, &j);
  ia.clear(); ib.clear(); int st = 1;
  while (i >= 0 && j >= 0) {
    u8 fl = W.T[(size_t)(i + j) * pitch + i];
    if (st == 1) { int s = fl & 3; if (!s) break; if (s == 1) { ia.push_back(i); ib.push_back(j); --i; --j; } else st = s; }
    else if (st == 2) { if (!(fl & 4)) st = 1; --j; }
    else { if (!(fl & 8)) st = 1; --i; }
  }
  std::reverse(ia.begin(), ia.end()); std::reverse(ib.begin(), ib.end());
}

struct Cand { float q; Pose P; };   // a superposition and its quick estimate

// Seeding: local alignment of descriptor tokens, then superpositions from all of it, from windows of it, and
// from the strongest ungapped fragments.
inline void seed_poses(const Chain& A, const Chain& B, const float M[21][21], const AParams& p, Work& W, std::vector<Cand>& cands) {
  const int st = p.tok; int m, n; float s1;
  std::vector<i32> xa, xb, ia, ib;
  bool whole = (i64)(A.L / st + 1) * (B.L / st + 1) <= SEED_CELLS;
  if (whole) {
    i64 pitch; seed_table2(A, B, M, p, W, m, n, pitch);
    sw2(m, n, pitch, p.go, p.ge * st, W, xa, xb, s1);
    int cap = (n + 15) / 16 * 16; for (int i = 0; i < m; ++i) std::memcpy(W.S.data() + (size_t)i * n, W.R_.data() + (size_t)i * cap, n * 4);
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
  auto add = [&](const Pose& P) { cands.push_back({quick(A, B, P, s2, 1.f, W), P}); };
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
// the chains) or a known superposition (through a common relative) the seeding stage is skipped and that start is refined.
// With out == nullptr only the alignment is wanted.
inline Aln align_pair(const Chain& A, const Chain& B, const AParams& p, Work& W, float* out, const Aln* known = nullptr, const Pose* start = nullptr) {
  if (out) std::fill(out, out + NCH, 0.f);
  Aln best;
  if (A.L < 8 || B.L < 8) return best;
  float M[21][21]; comp_matrix(A, B, M);
  const float s2 = p.d0 * p.d0; std::vector<Cand> cands;
  std::vector<Pose> used; V3 ctr = A.s[A.L / 2];
  if (start) {
    used.push_back(*start);
    best = refine(A, B, *start, p, W, 1.f, p.niter);
  }
  const int max_seeds = (int)used.size() + p.nseed;
  if (!known && (!start || (int)best.a.size() < 16 || best.score < 0.22f * (float)std::min(A.L, B.L))) seed_poses(A, B, M, p, W, cands);
  else if (known && (int)known->a.size() >= 6) cands.push_back({0.f, refit(A, B, known->a, known->b, s2, 1.f, fit(A, B, known->a.data(), known->b.data(), nullptr, (int)known->a.size(), 1.f), 4, W.w)});
  std::stable_sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.q > y.q; });
  for (auto& c : cands) {
    if ((int)used.size() >= max_seeds) break;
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
  if (!out) return best;
  out[0] = best.score;

  // Control: the same correspondence superposed with the mirror image of A.
  Pose bm = refit(A, B, best.a, best.b, s2, -1.f, fit(A, B, best.a.data(), best.b.data(), nullptr, K, -1.f), 4, W.w);
  out[1] = refine(A, B, bm, p, W, -1.f, 2, 1.f).score;

  double aa = 0, aa2 = 0;
  for (int q = 0; q < K; ++q) {
    int i = best.a[q], j = best.b[q]; float w = best.w[q];
    aa += w * M[A.aa[i]][B.aa[j]]; aa2 += w * w;
  }
  out[2] = (float)contact_excess(A, B, best, W, p.tol);
  out[3] = (float)(aa / std::sqrt(aa2 + 10.0));
  return best;
}

}  // namespace s3
