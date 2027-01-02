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

// Probability that a link holds, squared: a wrong link costs a neighbourhood, a missing one a single voice.
// E is the number of matches this good expected by chance in the database; one chance match makes a link
// as likely wrong as right.
inline float link_weight(const Basis& B, int n_db, double t) { double p = 1 / (1 + n_db * null_tail(B, t)); return (float)(p * p); }

// Pooling shrinks the null of S: n voices with null correlation rho have exponential tails that are
// 1 / (rho + (1 - rho) / n) times steeper. Dividing by that factor restores the pairwise null law.
inline double tail_factor(const Basis& B, double n) { return B.rho + (1 - B.rho) / std::max(1.0, n); }

struct PoolWork { std::vector<i32> pos; std::vector<double> acc, den, sq; std::vector<i32> cov, mark; std::vector<float> cand; };

struct Pooled { float s, t, gain; };   // pooled score, test statistic, d s / d z

// One pass over the row R of a chain. row(k) gives the stored row of partner R[k]; `self` is the chain's own
// index in the database (or -1) and `hide` an entry to ignore (or -1).
template <class Row> inline void pool_row(const Basis& B, const std::vector<Edge>& R, Row row, int self, int hide, PoolWork& W, std::vector<Pooled>& out, size_t n_db) {
  const int K = (int)R.size(); out.resize(K);
  if (W.pos.size() < n_db) W.pos.assign(n_db, -1);
  for (int k = 0; k < K; ++k) W.pos[R[k].j] = k;
  W.cov.resize(K); W.acc.resize(2 * (size_t)K); W.den.resize(2 * (size_t)K); W.sq.resize(2 * (size_t)K);
  double *aA = W.acc.data(), *aB = aA + K, *dA = W.den.data(), *dB = dA + K, *qA = W.sq.data(), *qB = qA + K;
  for (int k = 0; k < K; ++k) {
    double w = R[k].w; W.cov[k] = std::max(1, popcount64(R[k].fi));
    aA[k] = aB[k] = R[k].z + w * R[k].s; dA[k] = dB[k] = 1 + w; qA[k] = qB[k] = (1 + w) * (1 + w);
  }
  auto add = [](double& a, double& d, double& q, double w, double v) { a += w * v; d += w; q += w * w; };
  auto beyond = [](double z, double link) { return z > link ? z - link : 0.0; };
  for (int u = 0; u < K; ++u) {
    const double wu = R[u].w; const bool follow = wu > WMIN;
    // every relative u of q has a voice on every t, zero unless the row of u says otherwise
    if (follow) for (int t = 0; t < K; ++t) if (t != u) {
      add(aA[t], dA[t], qA[t], wu * popcount64(R[u].fi & R[t].fi) / W.cov[t], beyond(R[t].z, R[u].s));
    }
    const int cu = std::max(1, popcount64(R[u].fj));
    auto span = row(u);
    for (const Edge* e = span.first; e != span.second; ++e) {
      if (e->j == self || e->j == hide) continue;
      const int p = W.pos[e->j];
      if (p >= 0 && follow) {        // q - u - t, t = R[p]
        double a = wu * popcount64(R[u].fi & R[p].fi) / W.cov[p];
        double o = (double)popcount64(R[u].fj & e->fi) / std::max(1, popcount64(e->fi)), k = a * (1 - e->w * (1 - o));
        dA[p] += k - a; qA[p] += k * k - a * a; aA[p] += k * std::min(R[u].s, e->s) + (k - a) * beyond(R[p].z, R[u].s);
      }
      if (e->w > WMIN) {             // t - v - q, t = R[u], v = e->j
        double a = e->w * (double)popcount64(e->fi & R[u].fj) / cu;
        if (p < 0) add(aB[u], dB[u], qB[u], a, beyond(R[u].z, e->s));
        else {
          double o = (double)popcount64(e->fj & R[p].fj) / std::max(1, popcount64(R[p].fj)), k = a * (1 - R[p].w * (1 - o));
          add(aB[u], dB[u], qB[u], k, std::min(e->s, R[p].s) + beyond(R[u].z, e->s));
        }
      }
    }
  }
  for (int k = 0; k < K; ++k) {
    W.pos[R[k].j] = -1;
    double s = 0.5 * (aA[k] / dA[k] + aB[k] / dB[k]), n = dA[k] * dA[k] / qA[k] + dB[k] * dB[k] / qB[k] - 1, f = tail_factor(B, n);
    out[k] = {(float)s, (float)(s / f), (float)(0.5 * (1 / dA[k] + 1 / dB[k]))};
  }
}

inline void restart(const Basis& B, int n_db, std::vector<Edge>& R) { for (auto& e : R) { e.s = e.z; e.w = link_weight(B, n_db, e.z); } }

// Partners of confident relatives that are not in the row yet, best supported first, with the test
// statistic they would reach if the pair itself turned out to add nothing for or against.
template <class Row> inline void propose(const Basis& B, const std::vector<Edge>& R, Row row, int self, int hide, int want, PoolWork& W, size_t n_db, std::vector<i32>& out, std::vector<float>& score) {
  out.clear(); score.clear(); if (want <= 0) return;
  if (W.pos.size() < n_db) W.pos.assign(n_db, -1);
  if (W.cand.size() < n_db) W.cand.assign(n_db, 0.f);
  for (auto& e : R) W.pos[e.j] = 0;
  W.mark.clear();
  for (int u = 0; u < (int)R.size(); ++u) {
    if (!(R[u].w > WMIN)) continue;
    // Weighed, as in the pooled score, against the relatives that cover the same part of the row's chain: the
    // relatives of one domain say nothing about the partners of another.
    double d = 0, d2 = 0; const int ci = std::max(1, popcount64(R[u].fi));
    for (auto& v : R) if (v.w > WMIN) { double a = (double)v.w * popcount64(R[u].fi & v.fi) / ci; d += a; d2 += a * a; }
    const float f = d > 0 ? (float)(1 / (d * tail_factor(B, d * d / d2))) : 0.f;
    auto span = row(u); const int cu = std::max(1, popcount64(R[u].fj));
    for (const Edge* e = span.first; e != span.second; ++e) {
      if (e->j == self || e->j == hide || W.pos[e->j] >= 0 || !(e->s > 0)) continue;
      float v = f * R[u].w * std::min(R[u].s, e->s) * (float)popcount64(R[u].fj & e->fi) / (float)cu;
      if (!(v > 0)) continue;
      if (W.cand[e->j] == 0.f) W.mark.push_back(e->j);
      W.cand[e->j] += v;
    }
  }
  for (auto& e : R) W.pos[e.j] = -1;
  out = W.mark;
  auto better = [&](i32 a, i32 b) { return W.cand[a] != W.cand[b] ? W.cand[a] > W.cand[b] : a < b; };
  if ((int)out.size() > want) { std::nth_element(out.begin(), out.begin() + want, out.end(), better); out.resize(want); }
  std::sort(out.begin(), out.end(), better);
  for (i32 j : out) score.push_back(W.cand[j]);
  for (i32 j : W.mark) W.cand[j] = 0;
}

}  // namespace s3
