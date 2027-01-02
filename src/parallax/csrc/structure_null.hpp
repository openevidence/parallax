// Structure search: the fitted constants ("basis") and the null law that turns evidence into scores.
#pragma once
#include "structure_align.hpp"
#include "structure_scan.hpp"
#include <type_traits>

namespace s3 {

constexpr int NC = 3;    // evidence channels: superposition excess, contact excess, sequence
constexpr int NX = 5;    // covariates of the null model

// Everything that is fitted. scripts/fit_structure_basis.py produces it from unlabelled structures and
// their reversed traces; it is never refitted on a user's database, so a pair scores the same everywhere.
struct Basis {
  Whitener w1, w2;                       // residues; blocks of SBLK residues
  Codebook cb{};
  double b[NC][NX] = {{0}}, g[NC][NX] = {{0}}, k[NC] = {1, 1, 1};   // mean, log-variance, scale of each channel
  double llo = 0, lhi = 0;               // log-length range covered by the fit
  double mean0 = 0, sd0 = 1;             // of the channel sum
  double gmu[NG] = {0}, gsd[NG] = {0};   // standardization of the chain summary
  double gm[2 * NG + 1] = {0}, gs[2 * NG + 1] = {0};   // background mean and log sd: linear and squared terms, constant
  double bounds[4] = {0, 0, 0, 0};       // range of both predictions over the fitted chains
  double rama[RG * RG] = {0};            // log density of backbone torsions
  double mean = 0, sd = 1;               // of the score after the background correction
  double lambda = 1, mu = 0;             // P(z > s) = 1 / (1 + exp(lambda (s - mu)))
  double rho = 0;                        // null correlation between two relatives of one family
  double mid = 0;                        // score at which a pair is as likely related as not

  static constexpr size_t SIZE = 2 * (NF + (size_t)NF * ND) + PM * PK * PD + 2 * NC * NX + NC + 10 + 2 * NG + 2 * (2 * NG + 1) + 4 + RG * RG;
  template <class F> void each(F f) {
    for (Whitener* w : {&w1, &w2}) { for (float& x : w->mu) f(x); for (float& x : w->W) f(x); }
    for (auto& m : cb.c) for (auto& c : m) for (float& x : c) f(x);
    for (auto& r : b) for (double& x : r) f(x);
    for (auto& r : g) for (double& x : r) f(x);
    for (double& x : k) f(x);
    for (double* x : {&llo, &lhi, &mean0, &sd0, &mean, &sd, &lambda, &mu, &rho, &mid}) f(*x);
    for (double& x : gmu) f(x);
    for (double& x : gsd) f(x);
    for (double& x : gm) f(x);
    for (double& x : gs) f(x);
    for (double& x : bounds) f(x);
    for (double& x : rama) f(x);
  }
  void set(const double* v) { each([&](auto& x) { x = (std::remove_reference_t<decltype(x)>)*v++; }); }
  void get(double* v) { each([&](auto& x) { *v++ = (double)x; }); }
};

// Extensive evidence is divided by the square root of the geometric mean length.
inline void channels(const float* o, int la, int lb, double* c) {
  double r = std::sqrt(std::sqrt((double)std::max(1, la) * (double)std::max(1, lb)));
  c[0] = (o[0] - o[1]) / r; c[1] = o[2] / r; c[2] = o[3];
}

constexpr double SQUASH = 10.0;  // arcsinh scale: linear for ordinary evidence, logarithmic for near-identical chains

// Some folds resemble many unrelated ones. How a chain scores against unrelated chains is predicted from
// its summary, so the correction depends on the chain alone and on no database.
inline void predict_background(const Basis& B, const double* g, Chain& c) {
  double m = B.gm[2 * NG], s = B.gs[2 * NG];
  for (int a = 0; a < NG; ++a) {
    double x = B.gsd[a] > 0 ? std::max(-4.0, std::min(4.0, (g[a] - B.gmu[a]) / B.gsd[a])) : 0;
    m += B.gm[a] * x + B.gm[NG + a] * x * x; s += B.gs[a] * x + B.gs[NG + a] * x * x;
  }
  c.bg_mean = (float)std::max(B.bounds[0], std::min(B.bounds[1], m));
  c.bg_sd = (float)std::exp(std::max(B.bounds[2], std::min(B.bounds[3], s)));
}

// The same atoms can be read in four ways: from either end, and as they are or mirrored. Exchanging the ends
// exchanges phi and psi, mirroring changes their sign. Sets the probability of each reading, all four being
// equally likely beforehand; without backbone atoms they stay so, as a CA trace cannot tell.
inline void set_reading(const Basis& B, Chain& c) {
  double l[4] = {0, 0, 0, 0}, top, sum = 0; auto f = [&](int a, int b) { return B.rama[a * RG + b]; };
  for (int i = 0; i < c.L; ++i) { int p = c.rama[2 * (size_t)i], s = c.rama[2 * (size_t)i + 1]; if (p < 0) continue; l[0] += f(p, s); l[1] += f(s, p); l[2] += f(RG - 1 - p, RG - 1 - s); l[3] += f(RG - 1 - s, RG - 1 - p); }
  top = *std::max_element(l, l + 4); for (double& v : l) { v = std::exp(v - top); sum += v; }
  for (int k = 0; k < 4; ++k) c.reading[k] = (float)(l[k] / sum);
}
// How much likelier the two chains are to be read the same way than independently, at most 1. It is 1 for a
// chain and itself, whatever its hand, and when either reading is unknown; 0 when the readings conflict.
inline double same_reading(const float* a, const float* c) {
  double s = 0; for (int k = 0; k < 4; ++k) s += (double)a[k] * c[k];
  return std::min(1.0, 4 * s);
}

// What the score of a pair needs to know about each chain besides its length.
struct Ground {
  float bg_mean = 0, bg_sd = 1, reading[4] = {0.25f, 0.25f, 0.25f, 0.25f};
  Ground() = default;
  Ground(const Chain& c) : bg_mean(c.bg_mean), bg_sd(c.bg_sd) { std::memcpy(reading, c.reading, sizeof reading); }
};

// Standardized evidence of one aligned pair, weighted by the agreement of the two readings. la and lb are the
// lengths over which the evidence was gathered.
inline double pair_score(const Basis& B, const float* o, int la, int lb, const Ground& A, const Ground& C) {
  double c[NC]; channels(o, la, lb, c);
  double a = std::max(B.llo, std::min(B.lhi, std::log((double)std::max(1, std::min(la, lb)))));
  double z = std::max(B.llo, std::min(B.lhi, std::log((double)std::max(1, std::max(la, lb)))));
  double u = a - 5, v = z - a, x[NX] = {1, u, u * u, v, u * v}, s = 0;
  for (int q = 0; q < NC; ++q) {
    double m = 0, l = 0; for (int i = 0; i < NX; ++i) { m += B.b[q][i] * x[i]; l += B.g[q][i] * x[i]; }
    s += SQUASH * std::asinh((c[q] - m) / (B.k[q] * std::exp(0.5 * l)) / SQUASH);
  }
  s = ((s - B.mean0) / B.sd0 - 0.5 * ((double)A.bg_mean + C.bg_mean)) / std::sqrt((double)A.bg_sd * C.bg_sd);
  return (s - B.mean) / B.sd * same_reading(A.reading, C.reading);
}
inline double pair_score(const Basis& B, const float* o, const Chain& A, const Chain& C) { return pair_score(B, o, A.L, C.L, Ground(A), Ground(C)); }

inline double null_tail(const Basis& B, double s) { return 1 / (1 + std::exp(std::min(700.0, B.lambda * (s - B.mu)))); }
// Number of comparisons in which one match as good as the midpoint is expected by chance.
inline double mid_count(const Basis& B) { return 1 / null_tail(B, B.mid); }
// The score above which N comparisons give fewer than `e` chance matches.
inline double score_at(const Basis& B, double N, double e) { const double q = e / N; return q >= 1 ? -std::numeric_limits<double>::infinity() : B.mu + std::log(1 / q - 1) / B.lambda; }
inline double bits(const Basis& B, double s) { return B.lambda * (s - B.mu) / std::log(2.0); }

}  // namespace s3
