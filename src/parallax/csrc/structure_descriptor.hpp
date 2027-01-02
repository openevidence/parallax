// Structure search: rotation-invariant, pleat-phase-invariant residue descriptor.
#pragma once
#include "structure_geometry.hpp"

namespace s3 {

constexpr int NF = 96;

inline float seqmean(const std::vector<float>& v, const Chain& c, int i, int a, int b) {
  float s = 0, n = 0;
  for (int k = a; k <= b; ++k) { int j = i + k; if (j >= c.seg0[i] && j < c.seg1[i]) { s += v[j]; n += 1; } }
  return n > 0 ? s / n : 0.f;
}

// Raw features F[L*NF].
inline void raw_desc(const Chain& c, float* F) {
  int L = c.L;
  std::fill(F, F + (size_t)L * NF, 0.f);
  std::vector<float> lb(L), lg(L);
  for (int i = 0; i < L; ++i) { lb[i] = std::log1p(c.bur[i]); lg[i] = std::log1p(4 * c.brg[i]); }
  for (int i = 0; i < L; ++i) {
    float* f = F + (size_t)i * NF;
    // [0,24): conformation along the chain at several offsets
    static const int off[6][2] = {{-1, 1}, {-5, -2}, {2, 5}, {-12, -6}, {6, 12}, {-24, 24}};
    for (int o = 0; o < 6; ++o) {
      f[o * 4 + 0] = seqmean(c.hel, c, i, off[o][0], off[o][1]);
      f[o * 4 + 1] = seqmean(c.ext, c, i, off[o][0], off[o][1]);
      f[o * 4 + 2] = seqmean(lb, c, i, off[o][0], off[o][1]);
      f[o * 4 + 3] = seqmean(o < 3 ? c.chi : lg, c, i, off[o][0], off[o][1]);
    }
    // [24,32): where the chain goes before and after, in the local frame
    V3 t = c.t[i], n = c.n[i], b = cross(t, n);
    float nw = c.nw[i];
    int k = 24;
    for (int o : {-8, 8, -20, 20}) {
      int j = std::min(c.seg1[i] - 1, std::max(c.seg0[i], i + o));
      V3 u = c.s[j] - c.s[i]; float d = norm(u) + 4.f;
      f[k++] = dot(u, t) / d;
      f[k++] = nw * dot(u, n) / d;
    }
    // [32,96): neighbourhood moments in four sequence-separation classes
    float acc[4][16] = {{0}};
    for (int q = c.nbo[i]; q < c.nbo[i + 1]; ++q) {
      int j = c.nb[q].j; float d = c.nb[q].d;
      int sp = j - i, as = std::abs(sp);
      V3 u = (c.s[j] - c.s[i]) * (1 / (d + 1e-3f));
      V3 tj = c.t[j];
      float w = win(d * d, R_NB * R_NB);
      float wn = w * kern(d * d, 64.f);           // emphasises the first shell
      float far = (float)as * as / ((float)as * as + 400.f);  // smooth near/far split at 20 residues
      float a1 = dot(u, t), a2 = dot(u, tj), a3 = dot(t, tj), a4 = dot(cross(t, tj), u);
      float r1 = nw * dot(u, n), r2 = nw * dot(u, b);
      float m1 = nw * dot(tj, n), m2 = nw * dot(tj, b);
      float bw = bridge_w(c, i, j, d);
      float v[16] = {w, wn, wn * a1, wn * a2, wn * a3, wn * a4, wn * r1, wn * r2, wn * m1, wn * m2,
                     wn * c.hel[j], wn * c.ext[j], bw * (a3 > 0 ? 1.f : 0.f), bw * (a3 > 0 ? 0.f : 1.f), w * a3, wn * a1 * a1};
      int side = sp > 0 ? 2 : 0;
      for (int z = 0; z < 16; ++z) { acc[side][z] += (1 - far) * v[z]; acc[side + 1][z] += far * v[z]; }
    }
    for (int g = 0; g < 4; ++g) {
      float* o = f + 32 + g * 16; const float* a = acc[g];
      float inv = 1 / (a[1] + 1.0f), invw = 1 / (a[0] + 2.0f);
      o[0] = std::log1p(a[0]); o[1] = std::log1p(a[1]);
      for (int z = 2; z < 12; ++z) o[z] = a[z] * inv;
      o[12] = std::log1p(4 * a[12]); o[13] = std::log1p(4 * a[13]);
      o[14] = a[14] * invw; o[15] = a[15] * inv;
    }
  }
}

// Chain-level summary: mean descriptor, composition, log length.
constexpr int NG = NF + 21;
inline void chain_summary(const Chain& c, const float* F, double* g) {
  std::fill(g, g + NG, 0.0);
  for (int i = 0; i < c.L; ++i) for (int a = 0; a < NF; ++a) g[a] += F[(size_t)i * NF + a];
  for (int a = 0; a < NF; ++a) g[a] /= std::max(1, c.L);
  for (int a = 0; a < 20; ++a) g[NF + a] = c.faa[a];
  g[NF + 20] = std::log((double)std::max(1, c.L));
}

// Whitening projection onto ND axes, fitted once on unlabelled structures and shipped.
struct Whitener {
  float mu[NF] = {0}; float W[NF * ND] = {0};
  void apply(const float* f, float* z) const {
    std::fill(z, z + ND, 0.f);
    for (int a = 0; a < NF; ++a) { float x = f[a] - mu[a]; const float* w = W + a * ND; for (int k = 0; k < ND; ++k) z[k] += x * w[k]; }
    for (int k = 0; k < ND; ++k) z[k] = std::max(-4.f, std::min(4.f, z[k]));
  }
};

// Gaussian log-likelihood ratio between "correlated with rho" and "independent", tempered for
// the correlation of neighbouring residues: LLR = <u,v> + b_u + b_v.
constexpr double RHO = 0.5, TEMP = 0.3;
constexpr float DQ = 24.f;
inline float llr_a() { return (float)(TEMP * RHO / (1 - RHO * RHO)); }
inline float llr_b() { return (float)(TEMP * RHO * RHO / (2 * (1 - RHO * RHO))); }
inline float llr_c() { return (float)(TEMP * -0.5 * std::log(1 - RHO * RHO)); }

inline void encode(const Whitener& Wh, const float* F, Chain& c) {
  c.desc.assign((size_t)c.L * ND, 0); c.bias.assign(c.L, 0);
  float sa = std::sqrt(llr_a()) * DQ, sb = llr_b(), c0 = 0.5f * ND * llr_c();
  float z[ND];
  for (int i = 0; i < c.L; ++i) {
    Wh.apply(F + (size_t)i * NF, z); float b = c0;
    for (int k = 0; k < ND; ++k) { b -= sb * z[k] * z[k]; c.desc[(size_t)i * ND + k] = (i8)std::lrint(std::max(-127.f, std::min(127.f, z[k] * sa))); }
    c.bias[i] = b;
  }
}

}  // namespace s3
