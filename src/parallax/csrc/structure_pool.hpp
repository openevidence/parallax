// Structure search: pooling of evidence over relatives.
//
// For a pair (q, t) the score z(q,t) is averaged with what the relatives u of q say about t. Three rules
// keep the average honest:
//   weakest link   u speaks for the pair with min(S(q,u), S(u,t)), and against it only up to S(q,u): a chain
//                  of evidence, either way, is no stronger than its weaker link. What z(q,t) has beyond
//                  S(q,u) stands;
//   coverage       u counts in proportion to the share of q's residues aligned with t that u also covers,
//                  so the domains of a multi-domain chain are judged separately;
//   same region    u is left out to the extent that it relates to t through other residues than to q,
//                  so a multi-domain chain does not join its domains' families.
// The same is done from the side of t and the two are averaged.
//
// Where several relatives already speak about a stretch of q, the score of one more pair there moves the average
// little. Such a pair need not be aligned: its score is inferred from those relatives, by the same rules.
#pragma once
#include "structure_null.hpp"

namespace s3 {

struct Edge {
  i32 j; float z;        // partner, pair score
  float s, w;            // pooled score, link weight
  u64 fi, fj;            // residues covered by the alignment, on this chain and on the partner (64 equal bins)
};
static_assert(sizeof(Edge) == 32, "Edge layout");

constexpr float WMIN = 1e-4f;   // links below this weight are not followed
constexpr int PASSES = 3;
constexpr double OUTWEIGH = 2;  // mass of voices from which a pair's own score, of mass 1, is outvoted

// Probability that a link holds, squared: a wrong link costs a neighbourhood, a missing one a single voice.
// It is one half at the fitted midpoint, whatever the size of the database, so that what two chains say about
// each other does not depend on how many others were stored with them. N = mid_count(B).
inline float link_weight(const Basis& B, double N, double t) { double p = 1 / (1 + N * null_tail(B, t)); return (float)(p * p); }

// Pooling shrinks the null of S: n voices with null correlation rho have exponential tails that are
// 1 / (rho + (1 - rho) / n) times steeper. Dividing by that factor restores the pairwise null law.
inline double tail_factor(const Basis& B, double n) { return B.rho + (1 - B.rho) / std::max(1.0, n); }

// A partner proposed by the relatives in a row.
struct Proposal {
  i32 j, via;            // the partner, and the member of the row that leads to it most strongly
  float t;               // test statistic expected if the pair itself adds nothing
  float z;               // inferred pair score
  float mass;            // mass of the voices over the stretch of the row's chain that `via` covers
  u64 fi, fj;            // inferred coverage on the row's chain and on j
};

struct Pooled { float s, t, gain; };   // pooled score, test statistic, d s / d z

S3_BODY double beyond(double z, double link) { return z > link ? z - link : 0.0; }

// 1 / n for every count of covered bins.
struct Inverse { double v[65]; Inverse() { v[0] = 1; for (int i = 1; i <= 64; ++i) v[i] = 1.0 / i; } };
inline const double* inverse_counts() { static const Inverse t; return t.v; }
S3_BODY int count1(u64 f) { const int c = popcount64(f); return c ? c : 1; }

// An edge of the row of member u that leads to member p, with the counts of shared bins, which stay fixed between passes.
struct Tri { i32 p; float s, w; u8 a, sh, ce, cb; };

struct PoolWork {
  std::vector<i32> pos, mark, live, cj, toff;
  std::vector<double> acc, inv, zz, ww, fixed, mass;
  std::vector<u64> ff;
  std::vector<float> cand;
  std::vector<Tri> tri;
  struct Lead { float best; i32 via, link; u64 ei, ej; };
  struct Link { i32 u, next; float z, w; u8 sh, ce; };
  std::vector<Lead> lead; std::vector<Link> links;
};

// Sums of the voices on every member of a row, from the side of the row's chain (A) and from the side of the member (B).
struct Voices {
  int K, from; const Edge* E; const double *I, *inv, *zz, *ww; const u64* ff; const i32* cj;
  double *aA, *aB, *dA, *dB, *qA, *qB;
};

S3_BODY void lay_out(const std::vector<Edge>& R, PoolWork& W) {
  const int K = (int)R.size(); const double* I = inverse_counts();
  W.inv.resize(K); W.zz.resize(K); W.ff.resize(K); W.cj.resize(K); W.ww.resize(K); W.acc.resize(6 * (size_t)K);
  for (int k = 0; k < K; ++k) { W.inv[k] = I[count1(R[k].fi)]; W.cj[k] = count1(R[k].fj); W.zz[k] = R[k].z; W.ff[k] = R[k].fi; }
}

S3_BODY Voices open_voices(const std::vector<Edge>& R, PoolWork& W, int from) {
  Voices V; const int K = (int)R.size(); V.K = K; V.from = from; V.E = R.data(); V.I = inverse_counts();
  V.inv = W.inv.data(); V.zz = W.zz.data(); V.ww = W.ww.data(); V.ff = W.ff.data(); V.cj = W.cj.data();
  V.aA = W.acc.data(); V.aB = V.aA + K; V.dA = V.aB + K; V.dB = V.dA + K; V.qA = V.dB + K; V.qB = V.qA + K;
  for (int k = 0; k < K; ++k) W.ww[k] = R[k].w;
  for (int k = from; k < K; ++k) {
    const double w = R[k].w;
    V.aA[k] = V.aB[k] = R[k].z + w * R[k].s; V.dA[k] = V.dB[k] = 1 + w; V.qA[k] = V.qB[k] = (1 + w) * (1 + w);
  }
  return V;
}

// Every relative u has a voice on every member t, zero unless the row of u says otherwise.
S3_BODY void silent(const Voices& V, int u) {
  const double wu = V.ww[u], su = V.E[u].s; const u64 fu = V.ff[u];
  double *aA = V.aA, *dA = V.dA, *qA = V.qA; const double *inv = V.inv, *zz = V.zz; const u64* ff = V.ff;
  double s0 = 0, s1 = 0, s2 = 0; const bool in = u >= V.from;
  if (in) { s0 = aA[u]; s1 = dA[u]; s2 = qA[u]; }
  for (int t = V.from; t < V.K; ++t) { const double a = wu * (popcount64(fu & ff[t]) * inv[t]); aA[t] += a * beyond(zz[t], su); dA[t] += a; qA[t] += a * a; }
  if (in) { aA[u] = s0; dA[u] = s1; qA[u] = s2; }
}
// q - u - t, t = member p.
S3_BODY void voice_a(const Voices& V, double wu, double su, int p, float es, float ew, int ca, int sh, int ce) {
  const double a = wu * (ca * V.inv[p]), k = a * (1 - ew * (1 - sh * V.I[ce]));
  V.dA[p] += k - a; V.qA[p] += k * k - a * a; V.aA[p] += k * std::min<double>(su, es) + (k - a) * beyond(V.zz[p], su);
}
// t - v - q, v = member p.
struct SideB {
  double a = 0, d = 0, q = 0;
};
S3_BODY void voice_b(const Voices& V, SideB& b, double zu, double icu, int p, float es, float ew, int sh, int cb) {
  const double k = ew * (sh * icu) * (1 - V.ww[p] * (1 - cb * V.I[V.cj[p]]));
  b.a += k * (std::min(es, V.E[p].s) + beyond(zu, es)); b.d += k; b.q += k * k;
}
S3_BODY void outside(SideB& b, double zu, double icu, float es, float ew, int sh) { const double a = ew * (sh * icu); b.a += a * beyond(zu, es); b.d += a; b.q += a * a; }
S3_BODY void add_b(const Voices& V, int u, const SideB& b) { V.aB[u] += b.a; V.dB[u] += b.d; V.qB[u] += b.q; }

S3_BODY void close_voices(const Basis& B, const Voices& V, std::vector<Pooled>& out) {
  out.resize(V.K);
  for (int k = V.from; k < V.K; ++k) {
    const double s = 0.5 * (V.aA[k] / V.dA[k] + V.aB[k] / V.dB[k]), n = V.dA[k] * V.dA[k] / V.qA[k] + V.dB[k] * V.dB[k] / V.qB[k] - 1, f = tail_factor(B, n);
    out[k] = {(float)s, (float)(s / f), (float)(0.5 * (1 / V.dA[k] + 1 / V.dB[k]))};
  }
}

S3_BODY i32* index_row(const std::vector<Edge>& R, PoolWork& W, size_t n_db) {
  if (W.pos.size() < n_db) W.pos.assign(n_db, -1);
  for (int k = 0; k < (int)R.size(); ++k) W.pos[R[k].j] = k;
  return W.pos.data();
}

// One pass over row R of chain `self` in a graph whose rows are sorted by partner. Only members from `from` on,
// those with partners above `self`, are computed. row(k) gives the row of partner R[k].
template <class Row> S3_BODY void sweep_row(const Basis& B, const std::vector<Edge>& R, Row& row, int self, int from, PoolWork& W, size_t n_db, std::vector<Pooled>& out) {
  const int K = (int)R.size(); out.resize(K); if (from >= K) return;
  lay_out(R, W); const Voices V = open_voices(R, W, from); i32* pos = index_row(R, W, n_db);
  for (int u = 0; u < K; ++u) {
    const Edge& U = R[u]; const bool follow = U.w > WMIN; const double wu = U.w, su = U.s, zu = U.z, icu = V.I[V.cj[u]];
    if (!follow && u < from) continue;
    if (follow) silent(V, u);
    auto span = row(u); const Edge* e = span.first; const Edge* const end = span.second;
    if (u < from) {
      for (e = std::upper_bound(e, end, (i32)self, [](i32 v, const Edge& x) { return v < x.j; }); e != end; ++e) {
        const int p = pos[e->j];
        if (p >= from) voice_a(V, wu, su, p, e->s, e->w, popcount64(U.fi & V.ff[p]), popcount64(U.fj & e->fi), count1(e->fi));
      }
      continue;
    }
    SideB b;
    for (; e != end; ++e) {
      const int p = pos[e->j]; const bool strong = e->w > WMIN;
      if (p < 0) { if (strong && e->j != self) outside(b, zu, icu, e->s, e->w, popcount64(U.fj & e->fi)); continue; }
      const int sh = popcount64(U.fj & e->fi);
      if (follow && p >= from) voice_a(V, wu, su, p, e->s, e->w, popcount64(U.fi & V.ff[p]), sh, count1(e->fi));
      if (strong) voice_b(V, b, zu, icu, p, e->s, e->w, sh, popcount64(e->fj & R[p].fj));
    }
    add_b(V, u, b);
  }
  for (int k = 0; k < K; ++k) pos[R[k].j] = -1;
  close_voices(B, V, out);
}

// The same for several passes over one row: what stays fixed is gathered first. `hide` is an entry to ignore (or -1).
template <class Row> S3_BODY void plan_row(const std::vector<Edge>& R, Row& row, int hide, PoolWork& W, size_t n_db) {
  const int K = (int)R.size(); const double* I = inverse_counts();
  lay_out(R, W); i32* pos = index_row(R, W, n_db);
  W.toff.resize(K + 1); W.fixed.resize(3 * (size_t)K); W.tri.clear();
  for (int u = 0; u < K; ++u) {
    W.toff[u] = (i32)W.tri.size();
    const Edge& U = R[u]; const double icu = I[W.cj[u]]; SideB b;
    auto span = row(u);
    for (const Edge* e = span.first; e != span.second; ++e) {
      const int p = pos[e->j]; const bool strong = e->w > WMIN;
      if (p < 0) { if (strong && e->j != hide) outside(b, U.z, icu, e->s, e->w, popcount64(U.fj & e->fi)); continue; }
      W.tri.push_back({p, e->s, e->w, (u8)popcount64(U.fi & R[p].fi), (u8)popcount64(U.fj & e->fi), (u8)count1(e->fi), (u8)(strong ? popcount64(e->fj & R[p].fj) : 0)});
    }
    W.fixed[3 * (size_t)u] = b.a; W.fixed[3 * (size_t)u + 1] = b.d; W.fixed[3 * (size_t)u + 2] = b.q;
  }
  W.toff[K] = (i32)W.tri.size();
  for (int k = 0; k < K; ++k) pos[R[k].j] = -1;
}

S3_BODY void pass_row(const Basis& B, const std::vector<Edge>& R, PoolWork& W, std::vector<Pooled>& out) {
  const int K = (int)R.size(); const Voices V = open_voices(R, W, 0);
  for (int u = 0; u < K; ++u) {
    const bool follow = R[u].w > WMIN; const double wu = R[u].w, su = R[u].s, zu = R[u].z, icu = V.I[V.cj[u]];
    if (follow) silent(V, u);
    SideB b; b.a = W.fixed[3 * (size_t)u]; b.d = W.fixed[3 * (size_t)u + 1]; b.q = W.fixed[3 * (size_t)u + 2];
    for (int r = W.toff[u]; r < W.toff[u + 1]; ++r) {
      const Tri& e = W.tri[r];
      if (follow) voice_a(V, wu, su, e.p, e.s, e.w, e.a, e.sh, e.ce);
      if (e.w > WMIN) voice_b(V, b, zu, icu, e.p, e.s, e.w, e.sh, e.cb);
    }
    add_b(V, u, b);
  }
  close_voices(B, V, out);
}

inline void restart(const Basis& B, double N, std::vector<Edge>& R) { for (auto& e : R) { e.s = e.z; e.w = link_weight(B, N, e.z); } }

// Bins of `to` that face the bins `sub` of `from`, two sides of one alignment, whose covered bins correspond in order.
inline u64 facing(u64 from, u64 to, u64 sub) {
  const int nf = popcount64(from), nt = popcount64(to);
  if (!nf || !nt || (sub & from) == from) return to;
  u64 r = 0; int k = 0, seen = 0; u64 f = from;   // bins [a, b) of `from` face bin k of `to`
  for (u64 m = to; m; m &= m - 1, ++k) {
    const int a = k * nf / nt, b = std::max(a + 1, (k + 1) * nf / nt);
    while (seen < a) { f &= f - 1; ++seen; }
    u64 g = f;
    for (int x = a; x < b; ++x, g &= g - 1) if (g & (~g + 1) & sub) { r |= m & (~m + 1); break; }
  }
  return r ? r : to;
}

// Mass of the voices in R over the stretch f of its chain, and the sum of their squares.
S3_BODY double voices_over(const std::vector<Edge>& R, const std::vector<i32>& live, u64 f, double& d2) {
  double d = 0; d2 = 0; const double ic = inverse_counts()[count1(f)];
  for (int v : live) { const double a = (double)R[v].w * (popcount64(f & R[v].fi) * ic); d += a; d2 += a * a; }
  return d;
}

// Partners of confident relatives that are not in the row yet, best supported first, at most `want` of them and
// none expected below `least`. With `only`, just the partners marked there. With `infer`, the score and coverage
// of each pair are inferred as well.
template <class Row> S3_BODY void propose_r(const Basis& B, const std::vector<Edge>& R, Row& row, int self, int hide, int want, double least, const char* only, bool infer, PoolWork& W, size_t n_db, std::vector<Proposal>& out) {
  out.clear(); if (want <= 0) return;
  if (W.pos.size() < n_db) W.pos.assign(n_db, -1);
  if (W.cand.size() < n_db) { W.cand.assign(n_db, 0.f); W.lead.resize(n_db); }
  i32* pos = W.pos.data(); float* cand = W.cand.data(); PoolWork::Lead* lead = W.lead.data();
  for (auto& e : R) pos[e.j] = 0;
  W.mark.clear(); W.live.clear(); W.links.clear(); W.mass.assign(R.size(), 0.0);
  for (int u = 0; u < (int)R.size(); ++u) if (R[u].w > WMIN) W.live.push_back(u);
  for (int u : W.live) {
    const Edge& U = R[u];
    // Weighed, as in the pooled score, against the relatives that cover the same part of the row's chain: the
    // relatives of one domain say nothing about the partners of another.
    double d2; const double d = voices_over(R, W.live, U.fi, d2);
    W.mass[u] = d;
    const float f = d > 0 ? (float)(1 / (d * tail_factor(B, d * d / d2))) : 0.f;
    auto span = row(u); const float cu = (float)count1(U.fj);
    for (const Edge* e = span.first; e != span.second; ++e) {
      const int j = e->j;
      if (pos[j] >= 0 || j == self || j == hide || !(e->s > 0) || (only && !only[j])) continue;
      const int shared = popcount64(U.fj & e->fi); const float sh = (float)shared;
      float v = f * U.w * std::min(U.s, e->s) * sh / cu;
      if (!(v > 0)) continue;
      const float z = std::min(U.z, e->z); PoolWork::Lead& l = lead[j];
      if (cand[j] == 0.f) { W.mark.push_back(j); l = {-1, u, -1, e->fi, e->fj}; }
      cand[j] += v;
      if (z > l.best) { l.best = z; l.via = u; l.ei = e->fi; l.ej = e->fj; }
      if (infer) { W.links.push_back({u, l.link, z, e->w, (u8)shared, (u8)count1(e->fi)}); l.link = (i32)W.links.size() - 1; }
    }
  }
  for (auto& e : R) pos[e.j] = -1;
  std::vector<i32>& M = W.mark; size_t keep = 0;
  for (i32 j : M) { if (cand[j] >= least) M[keep++] = j; else cand[j] = 0; }
  M.resize(keep);
  auto better = [&](i32 a, i32 b) { return cand[a] != cand[b] ? cand[a] > cand[b] : a < b; };
  if ((int)M.size() > want) { std::nth_element(M.begin(), M.begin() + want, M.end(), better); keep = (size_t)want; }
  std::sort(M.begin(), M.begin() + keep, better);
  out.reserve(keep);
  const double* I = inverse_counts();
  for (size_t k = 0; k < keep; ++k) {
    const int j = M[k]; const PoolWork::Lead& l = lead[j]; const Edge& U = R[l.via];
    Proposal p{j, l.via, cand[j], 0.f, (float)W.mass[l.via], 0, 0};
    if (infer) {
      // The inferred score is what the pooled score would be from the relatives alone: every voice over the
      // stretch that j would cover, weighed by the same three rules, and silent voices counting as zero.
      p.fi = facing(U.fj, U.fi, l.ei); p.fj = l.ej;
      const double ic = I[count1(p.fi)]; double d2, d = p.fi == U.fi ? W.mass[l.via] : voices_over(R, W.live, p.fi, d2), num = 0;
      p.mass = (float)d;
      for (i32 r = l.link; r >= 0; r = W.links[r].next) {
        const PoolWork::Link& x = W.links[r]; const Edge& V = R[x.u];
        const double a = (double)V.w * (popcount64(p.fi & V.fi) * ic), c = a * (1 - x.w * (1 - x.sh * I[x.ce]));
        num += c * x.z; d += c - a;
      }
      p.z = d > 0 ? (float)(num / d) : 0.f;
    }
    out.push_back(p);
  }
  for (i32 j : M) cand[j] = 0;
}

// Whether the relatives in the row outweigh what aligning the proposed pair would add.
inline bool inferable(const Proposal& p) { return p.mass >= OUTWEIGH && p.z > 0; }

#if S3_X86
template <class Row> __attribute__((target("avx2,popcnt"))) void sweep_row_w(const Basis& B, const std::vector<Edge>& R, Row& row, int self, int from, PoolWork& W, size_t n, std::vector<Pooled>& out) { sweep_row(B, R, row, self, from, W, n, out); }
template <class Row> __attribute__((target("avx2,popcnt"))) void plan_row_w(const std::vector<Edge>& R, Row& row, int hide, PoolWork& W, size_t n) { plan_row(R, row, hide, W, n); }
__attribute__((target("avx2,popcnt"))) inline void pass_row_w(const Basis& B, const std::vector<Edge>& R, PoolWork& W, std::vector<Pooled>& out) { pass_row(B, R, W, out); }
template <class Row> __attribute__((target("avx2,popcnt"))) void propose_r_w(const Basis& B, const std::vector<Edge>& R, Row& row, int self, int hide, int want, double least, const char* only, bool infer, PoolWork& W, size_t n, std::vector<Proposal>& out) { propose_r(B, R, row, self, hide, want, least, only, infer, W, n, out); }
#define S3_PICK(f, ...) do { if (isa_level() >= 1) f##_w(__VA_ARGS__); else f(__VA_ARGS__); } while (0)
#else
#define S3_PICK(f, ...) f(__VA_ARGS__)
#endif

template <class Row> inline void sweep(const Basis& B, const std::vector<Edge>& R, Row row, int self, int from, PoolWork& W, size_t n, std::vector<Pooled>& out) { S3_PICK(sweep_row, B, R, row, self, from, W, n, out); }
template <class Row> inline void plan(const std::vector<Edge>& R, Row row, int hide, PoolWork& W, size_t n) { S3_PICK(plan_row, R, row, hide, W, n); }
inline void pool_pass(const Basis& B, const std::vector<Edge>& R, PoolWork& W, std::vector<Pooled>& out) { S3_PICK(pass_row, B, R, W, out); }
template <class Row> inline void propose(const Basis& B, const std::vector<Edge>& R, Row row, int self, int hide, int want, PoolWork& W, size_t n, std::vector<Proposal>& out, bool infer, const char* only = nullptr, double least = -std::numeric_limits<double>::infinity()) { S3_PICK(propose_r, B, R, row, self, hide, want, least, only, infer, W, n, out); }

}  // namespace s3
