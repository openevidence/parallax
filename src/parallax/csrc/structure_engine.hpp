// Structure search: database construction and search.
#pragma once
#include "structure_pool.hpp"
#include "structure_store.hpp"
#include <sys/stat.h>

namespace s3 {

// Work per chain. These bound time, not the score of a pair.
struct Config {
  i32 ncand = 100;     // targets aligned per database entry after the scan
  i32 nexp = 50;       // and per round of proposals from its relatives
  i32 rounds = 2;      // of proposals while building
  i32 qcand = 32;      // targets aligned per query after the scan
  i32 qexp = 24;       // and per round of proposals,
  i32 qmax = 1000;     // up to this many in all,
  double qstop = 100;   // while the next proposal is expected to reach this E-value
};

// The library has one configuration. Builds for sensitivity studies define S3_ABLATION to change it.
inline Config& default_config() { static Config c; return c; }
inline AParams& default_aligner() { static AParams p; return p; }

struct Input { Coords X; const double* org; const u8* aa; const u8* brk; const i64* off; int n; };   // org: subtracted from X beforehand
struct Encoded { Chain c; std::vector<float> z; };  // z: block descriptors for the scan

constexpr u64 MAGIC = 0x3130424433535850ULL;  // "PXS3DB01"
constexpr i64 HEADER = 64;
inline u64 pkey(int a, int b) { return ((u64)(u32)std::min(a, b) << 32) | (u32)std::max(a, b); }

struct Hit {
  i32 target; i32 len;                    // input index of the database entry; its length
  double score, evalue, bits; float pair; // test statistic, and the score of the pair alone
  i32 qs, qe, ts, te, ident, nali;        // first and last aligned residue (0-based, inclusive)
  float tmq, tmt, rmsd, lddt;             // these and the superposition only on request
  float R[9]; double t[3];                // moves the query, as given, onto the target, as given
};
struct Result { std::vector<Hit> hits; std::vector<std::vector<i32>> a, b; };

struct SearchWork { ScanWork sw; Work aw; PoolWork pw; std::vector<float> F, Bm; double tm[4] = {0, 0, 0, 0}; i64 pairs = 0; };

constexpr int DOMAIN_MIN = 50, DOMAIN_MEAN = 150;  // residues

// A chain of several domains has several sets of relatives to find, so its share of work grows with its length.
inline int share(int k, int L) { return std::max(k, (int)((i64)k * L / DOMAIN_MEAN)); }

// Share of residues covered, as 64 equal bins.
inline u64 cover(const std::vector<i32>& x, int L) { u64 m = 0; for (i32 i : x) m |= (u64)1 << ((i64)i * 64 / L); return m; }

// Groups of near-identical sequences (at least 90% identity over 90% of both lengths, no gaps), found through shared
// minimal 8-mers. Only the first member enters the scan and the graph, so copies neither fill the
// shortlists nor outvote other relatives; the others are aligned when the first is hit.
// shift[i]: residue p of i faces p + shift[i] of its representative.
inline std::vector<i32> near_copies(const std::vector<std::vector<u8>>& seq, std::vector<i32>& shift) {
  const int KM = 8, SK = 4, BUCKET = 8; int n = (int)seq.size(); std::vector<i32> lead(n); shift.assign(n, 0);
  struct Key { u64 h; i32 at; };
  std::vector<std::vector<Key>> sk(n);
  parfor(n, [&](int, i64 i) {
    const auto& s = seq[i]; int L = (int)s.size(); std::vector<Key> v;
    for (int p = 0; p + KM <= L; ++p) { u64 h = 0; for (int q = 0; q < KM; ++q) h = h * 21 + s[p + q]; v.push_back({mix64(h), p}); }
    std::sort(v.begin(), v.end(), [](const Key& a, const Key& b) { return a.h != b.h ? a.h < b.h : a.at < b.at; });
    v.erase(std::unique(v.begin(), v.end(), [](const Key& a, const Key& b) { return a.h == b.h; }), v.end());
    if ((int)v.size() > SK) v.resize(SK);
    sk[i] = std::move(v);
  }, 64);
  auto same = [&](int i, int j, int d) {  // residue p of i faces p + d of j
    const auto &a = seq[i], &b = seq[j]; int la = (int)a.size(), lb = (int)b.size(), eq = 0;
    for (int p = std::max(0, -d); p < la && p + d < lb; ++p) eq += a[p] == b[p + d] && a[p] < 20;
    return eq >= 0.9 * std::max(la, lb);
  };
  std::unordered_map<u64, std::vector<std::pair<i32, i32>>> tab;
  for (int i = 0; i < n; ++i) {
    lead[i] = i;
    for (auto& k : sk[i]) {
      auto it = tab.find(k.h); if (it == tab.end()) continue;
      for (auto& e : it->second) if (same(i, e.first, e.second - k.at)) { lead[i] = e.first; shift[i] = e.second - k.at; break; }
      if (lead[i] != i) break;
    }
    if (lead[i] == i) for (auto& k : sk[i]) { auto& v = tab[k.h]; if ((int)v.size() < BUCKET) v.push_back({i, k.at}); }
  }
  return lead;
}

// Ranges and identities of an alignment; with detail, its superposition measures on the CA atoms: TM-score (Zhang and Skolnick 2004) under both
// lengths, RMSD after optimal superposition, and lDDT (Mariani et al. 2013, 15 A).
inline void measure(const Chain& A, const Chain& B, const Aln& al, bool detail, Hit& h) {
  int K = (int)al.a.size(); h.nali = K; h.ident = 0; if (!K) return;
  for (int q = 0; q < K; ++q) h.ident += A.aa[al.a[q]] == B.aa[al.b[q]] && A.aa[al.a[q]] < 20;
  h.qs = A.src.empty() ? al.a[0] : A.src[al.a[0]]; h.qe = A.src.empty() ? al.a[K - 1] : A.src[al.a[K - 1]]; h.ts = al.b[0]; h.te = al.b[K - 1];
  if (!detail) return;
  auto kabsch = [&](const std::vector<double>* w) {
    double ca[3] = {0}, cb[3] = {0}, ws = 0, M[9] = {0};
    for (int q = 0; q < K; ++q) { const V3 &a = A.ca[al.a[q]], &b = B.ca[al.b[q]]; double x = w ? (*w)[q] : 1; ws += x; ca[0] += x * a.x; ca[1] += x * a.y; ca[2] += x * a.z; cb[0] += x * b.x; cb[1] += x * b.y; cb[2] += x * b.z; }
    for (int d = 0; d < 3; ++d) { ca[d] /= ws; cb[d] /= ws; }
    for (int q = 0; q < K; ++q) {
      const V3 &a = A.ca[al.a[q]], &b = B.ca[al.b[q]]; double x = w ? (*w)[q] : 1, u[3] = {a.x - ca[0], a.y - ca[1], a.z - ca[2]}, v[3] = {b.x - cb[0], b.y - cb[1], b.z - cb[2]};
      for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) M[r * 3 + c] += x * u[r] * v[c];
    }
    Pose P; rot_from_cov(M, P.R); P.t = V3((float)cb[0], (float)cb[1], (float)cb[2]) - P.rot(V3((float)ca[0], (float)ca[1], (float)ca[2])); return P;
  };
  Pose P = kabsch(nullptr); double r2 = 0; for (int q = 0; q < K; ++q) r2 += norm2(P(A.ca[al.a[q]]) - B.ca[al.b[q]]);
  h.rmsd = (float)std::sqrt(r2 / K);
  Pose top;
  auto tm = [&](int L) {
    double d0 = L > 21 ? std::max(0.5, 1.24 * std::cbrt(L - 15.0) - 1.8) : 0.5, best = 0; std::vector<double> w(K);
    for (const Pose& s : {al.P, P}) {   // iterate from the alignment's pose and from the global fit
      Pose Q = s;
      for (int it = 0; it < 20; ++it) {
        double sum = 0; for (int q = 0; q < K; ++q) { double g = 1 / (1 + norm2(Q(A.ca[al.a[q]]) - B.ca[al.b[q]]) / (d0 * d0)); sum += g; w[q] = g * g; }
        if (sum > best) { best = sum; top = Q; } else if (it) break;
        Q = kabsch(&w);
      }
    }
    return (float)(best / L);
  };
  h.tmt = tm(B.L); h.tmq = tm(A.L);   // the pose kept is that of the TM-score under the query length
  for (int r = 0; r < 3; ++r) {       // from internal to input coordinates: F_b (R F_a^T (x - o_a) + t) + o_b
    for (int c = 0; c < 3; ++c) { double v = 0; for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) v += B.frame[r * 3 + i] * top.R[i * 3 + j] * A.frame[c * 3 + j]; h.R[r * 3 + c] = (float)v; }
    h.t[r] = B.origin[r] + B.frame[r * 3] * top.t.x + B.frame[r * 3 + 1] * top.t.y + B.frame[r * 3 + 2] * top.t.z;
  }
  for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) h.t[r] -= (double)h.R[r * 3 + c] * A.origin[c];
  std::vector<V3> pa(K), pb(K); for (int q = 0; q < K; ++q) { pa[q] = A.ca[al.a[q]]; pb[q] = B.ca[al.b[q]]; }
  std::vector<i32> map(A.L, -1); for (int q = 0; q < K; ++q) map[al.a[q]] = q;
  Grid g; g.build(A.ca.data(), A.L, 15.f); double ok = 0, tot = 0;
  for (int q = 0; q < K; ++q) { int seen = 0; g.around(pa[q], [&](int j) {
    float d = norm(A.ca[j] - pa[q]);
    if (j == al.a[q] || seen >= NB_MAX || d >= 15.f) return;
    ++seen; tot += 4;
    if (map[j] >= 0) { float e = std::fabs(d - norm(pb[map[j]] - pb[q])); ok += (e < 0.5f) + (e < 1.f) + (e < 2.f) + (e < 4.f); } }); }
  h.lddt = tot > 0 ? (float)(ok / tot) : 0.f;
}

struct DB {
  Config cfg = default_config(); AParams ap = default_aligner(); Basis basis; ScanIndex idx; Store store;
  int n = 0, m = 0;                    // entries; groups of near-identical entries
  std::vector<i32> L, orig, inv;       // in canonical order; orig gives the input index and inv undoes it
  std::vector<i32> mem_off, mem;       // members of each group, the representative first
  std::vector<i32> shift;              // of every entry against its representative, see near_copies
  std::vector<i64> row_off;            // stored rows of the relationship graph, in bytes
  std::vector<float> lnorm_;
  std::string names; double timing[8] = {0};

  static void load(const Input& in, int i, Chain& c) {
    i64 a = in.off[i], b = in.off[i + 1];
    ingest(c, in.X, a, in.aa ? in.aa + a : nullptr, in.brk ? in.brk + a : nullptr, (int)(b - a));
    if (in.org) for (int k = 0; k < 3; ++k) c.origin[k] += in.org[3 * (size_t)i + k];
  }
  static void check(const Input& in) {
    for (int i = 0; i < in.n; ++i) if (in.off[i + 1] < in.off[i] || in.off[i + 1] - in.off[i] > (1 << 24)) throw std::runtime_error("invalid chain length");
    if (in.n && in.off[0] < 0) throw std::runtime_error("invalid chain offset");
  }
  void encode_chain(Encoded& e, std::vector<float>& F, std::vector<float>& Bm) const {
    derive(e.c);
    F.resize((size_t)e.c.L * NF); raw_desc(e.c, F.data());
    encode(basis.w1, F.data(), e.c);
    double g[NG]; chain_summary(e.c, F.data(), g); predict_background(basis, g, e.c); set_reading(basis, e.c);
    int nb = block_means(F.data(), e.c.L, Bm); e.z.resize((size_t)nb * ND);
    for (int b = 0; b < nb; ++b) basis.w2.apply(&Bm[(size_t)b * NF], &e.z[(size_t)b * ND]);
  }
  static float qn(int l) { return std::pow((float)std::max(1, l), -0.3f); }
  int rep(int g) const { return mem[mem_off[g]]; }

  // Exhaustive coarse scan over the representatives; candidates in decreasing order.
  // Tokens [b0, b1) of the query are used; b1 < 0 means all.
  void candidates(const Encoded& q, int self, int K, ScanWork& W, std::vector<std::pair<float, i32>>& out, int b0 = 0, int b1 = -1) const {
    using P = std::pair<float, i32>; auto before = [](const P& a, const P& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; };
    out.clear(); int nb = (b1 < 0 ? (int)q.z.size() / ND : b1) - b0; if (nb <= 0 || m == 0 || K <= 0) return;
    std::vector<i8> lut; make_lut(basis.cb, q.z.data() + (size_t)b0 * ND, nb, lut);
    i16 o[LN]; float floor_ = 0, qq = qn(std::min(q.c.L, nb * SBLK));
    auto trim = [&] { if ((int)out.size() > K) { std::nth_element(out.begin(), out.begin() + K, out.end(), before); floor_ = out[K].first; out.resize(K); } };
    for (int b = 0; b < (int)idx.blen.size(); ++b) {
      scan_block(idx, b, lut.data(), nb, W, o);
      for (int l = 0; l < LN && b * LN + l < m; ++l) {
        if (o[l] <= 0) continue;
        int t = idx.order[b * LN + l]; if (t == self) continue;
        float v = o[l] / SSCALE * std::min(qq, lnorm_[t]);
        if (v >= floor_) out.push_back({v, t});
      }
      if ((int)out.size() > 4 * K + 32) trim();
    }
    trim(); std::sort(out.begin(), out.end(), before);
  }

  // Stretches of a chain that none of its likely relatives covers, as token ranges. They are scanned again
  // on their own, so that the strongest domain of a chain does not hide the others.
  static std::vector<std::pair<int, int>> uncovered(const std::vector<Edge>& R, int L) {
    u64 c = 0; for (auto& e : R) if (e.w > 0.25f) c |= e.fi;   // more likely related than not
    std::vector<std::pair<int, int>> out; if (!c) return out;
    for (int b = 0; b < 64;) {
      if (c >> b & 1) { ++b; continue; }
      int e = b; while (e < 64 && !(c >> e & 1)) ++e;
      int r0 = (int)(((i64)b * L + 63) / 64), r1 = (int)(((i64)e * L + 63) / 64);
      if (r1 - r0 >= DOMAIN_MIN) out.push_back({r0 / SBLK, (r1 + SBLK - 1) / SBLK});
      b = e;
    }
    return out;
  }

  // Shorter chain first, then content, so that both orders of a pair give the same result.
  static bool swapped(const Chain& a, const Chain& b) {
    if (a.L != b.L) return b.L < a.L;
    if (a.uid != b.uid) return b.uid < a.uid;
    int c = a.L ? std::memcmp(a.ca.data(), b.ca.data(), (size_t)a.L * sizeof(V3)) : 0; return c > 0;
  }
  float score(const Chain& a, const Chain& b, Work& W, Aln& al, float* o = nullptr, const Aln* known = nullptr) const {
    float e[NCH]; if (!o) o = e;
    if (swapped(a, b)) {
      Aln turned; if (known) { turned.a = known->b; turned.b = known->a; known = &turned; }
      al = align_pair(b, a, ap, W, o, known); std::swap(al.a, al.b);
      Pose P = al.P; for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) al.P.R[r * 3 + c] = P.R[c * 3 + r];
      al.P.t = al.P.rot(P.t) * -1.f;
    } else al = align_pair(a, b, ap, W, o, known);
    return al.a.empty() ? -std::numeric_limits<float>::infinity() : (float)pair_score(basis, o, a, b);
  }

  void build(const Input& in, const Basis& bs, const char* nm, size_t nm_len, const std::string& path);
  void open(const std::string& path);
  void query(const Input& in, int i, int hide, int K, double emax, bool detail, SearchWork& W, Result& res) const;
  const Chain& chain(int i, std::shared_ptr<const Chain>& hold) const { hold = const_cast<Store&>(store).get(i); return *hold; }
  void prepare() { inv.resize(n); for (int k = 0; k < n; ++k) inv[orig[k]] = k; lnorm_.resize(m); for (int g = 0; g < m; ++g) lnorm_[g] = qn(L[rep(g)]); }
};

using Rows = std::vector<std::vector<Edge>>;

inline void DB::build(const Input& in, const Basis& bs, const char* nm, size_t nm_len, const std::string& path) {
  double t0 = now(); auto lap = [&](int k) { double t = now(); timing[k] += t - t0; t0 = t; };
  check(in); n = in.n; basis = bs; names.assign(nm, nm_len);
  // Canonical order by content, so that results do not depend on input order.
  struct Key { i32 L; u64 uid, geo; i32 i; }; std::vector<Key> key(n); std::vector<std::vector<u8>> seq(n);
  parfor(n, [&](int, i64 i) {
    Chain c; load(in, (int)i, c); u64 g = 0;
    for (auto& v : c.ca) { u32 b[3]; std::memcpy(b, &v, 12); g = mix64(g ^ b[0]); g = mix64(g ^ b[1]); g = mix64(g ^ b[2]); }
    key[i] = {c.L, chain_uid(c), g, (i32)i}; seq[i] = std::move(c.aa);
  }, 64);
  std::sort(key.begin(), key.end(), [](const Key& a, const Key& b) { return a.L != b.L ? a.L < b.L : a.uid != b.uid ? a.uid < b.uid : a.geo != b.geo ? a.geo < b.geo : a.i < b.i; });
  L.resize(n); orig.resize(n); for (int i = 0; i < n; ++i) { L[i] = key[i].L; orig[i] = key[i].i; }
  {
    std::vector<std::vector<u8>> s(n); for (int i = 0; i < n; ++i) s[i] = std::move(seq[orig[i]]);
    std::vector<i32> lead = near_copies(s, shift), gid(n, -1); m = 0;
    for (int i = 0; i < n; ++i) if (lead[i] == i) gid[i] = m++;
    mem_off.assign((size_t)m + 1, 0); for (int i = 0; i < n; ++i) mem_off[gid[lead[i]] + 1]++;
    for (int g = 0; g < m; ++g) mem_off[g + 1] += mem_off[g];
    mem.resize(n); std::vector<i32> at(mem_off.begin(), mem_off.end() - 1); for (int i = 0; i < n; ++i) mem[at[gid[lead[i]]]++] = i;
  }
  prepare(); lap(0);

  // Encode in chunks and stream the records to disk.
  store.fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  if (store.fd < 0) throw std::runtime_error("cannot create " + path);
  i64 pos = HEADER; store.off.assign((size_t)n + 1, pos);
  const int CH = 2048, nt = nthreads(); std::vector<std::vector<float>> F(nt), Bm(nt);
  std::vector<std::vector<u8>> tok(n);
  for (int c0 = 0; c0 < n; c0 += CH) {
    int c1 = std::min(n, c0 + CH); std::vector<std::vector<char>> rec(c1 - c0);
    parfor(c1 - c0, [&](int w, i64 r) {
      Encoded e; load(in, orig[c0 + r], e.c); encode_chain(e, F[w], Bm[w]); pack(e.c, rec[r]);
      int nb = (int)e.z.size() / ND; auto& t = tok[c0 + r]; t.resize((size_t)nb * PM);
      for (int b = 0; b < nb; ++b) for (int k = 0; k < PM; ++k) t[(size_t)b * PM + k] = (u8)pq_assign(basis.cb, k, &e.z[(size_t)b * ND]);
    }, 8);
    std::vector<char> buf; i64 start = pos;
    for (int r = 0; r < c1 - c0; ++r) { buf.insert(buf.end(), rec[r].begin(), rec[r].end()); pos += (i64)rec[r].size(); store.off[c0 + r + 1] = pos; }
    pwrite_all(store.fd, buf.data(), buf.size(), start); drop_cache(store.fd, start, pos - start);
  }
  {
    std::vector<u8> all; std::vector<i64> off(1, 0);
    for (int g = 0; g < m; ++g) { auto& t = tok[rep(g)]; all.insert(all.end(), t.begin(), t.end()); off.push_back((i64)all.size() / PM); }
    idx.build(all, off);
  }
  std::vector<std::vector<u8>>().swap(tok); lap(1);

  // Shortlist of every group, aligned once per pair.
  std::vector<std::vector<u64>> mine(m); std::vector<ScanWork> sw(nt);
  {
    parfor(m, [&](int w, i64 r) {
      int g = m - 1 - (int)r; Encoded e; load(in, orig[rep(g)], e.c); encode_chain(e, F[w], Bm[w]);
      std::vector<std::pair<float, i32>> c; candidates(e, g, share(cfg.ncand, e.c.L), sw[w], c);
      for (auto& x : c) mine[g].push_back(pkey(g, x.second));
    }, 4);
  }
  lap(2);
  Rows rows(m); std::vector<u64> tried; std::vector<Work> W(nt); std::vector<PoolWork> pw(nt);
  auto view = [&](const std::vector<Edge>& R) { return [&rows, &R](int k) { auto& r = rows[R[k].j]; return std::make_pair(r.data(), r.data() + r.size()); }; };
  auto pool = [&] {
    parfor(m, [&](int, i64 g) { restart(basis, m, rows[g]); }, 64);
    for (int it = 0; it < PASSES; ++it) {
      std::vector<std::vector<float>> S(m), T(m);
      parfor(m, [&](int w, i64 g) {
        std::vector<Pooled> o; pool_row(basis, rows[g], view(rows[g]), (int)g, -1, pw[w], o, m);
        S[g].resize(o.size()); T[g].resize(o.size()); for (size_t k = 0; k < o.size(); ++k) { S[g][k] = o[k].s; T[g][k] = o[k].t; }
      }, 8);
      // both directions of an edge take the value computed for the lower index
      parfor(m, [&](int, i64 g) {
        for (size_t k = 0; k < rows[g].size(); ++k) {
          Edge& e = rows[g][k]; float s = S[g][k], t = T[g][k];
          if (e.j < g) { auto& r = rows[e.j]; size_t p = (size_t)(std::lower_bound(r.begin(), r.end(), (i32)g, [](const Edge& x, i32 v) { return x.j < v; }) - r.begin()); s = S[e.j][p]; t = T[e.j][p]; }
          e.s = s; e.w = link_weight(basis, m, t);
        }
      }, 64);
    }
  };
  for (int round = 0; round <= cfg.rounds; ++round) {
    std::vector<u64> ks; for (auto& v : mine) { ks.insert(ks.end(), v.begin(), v.end()); std::vector<u64>().swap(v); }
    std::sort(ks.begin(), ks.end()); ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
    { std::vector<u64> fresh; std::set_difference(ks.begin(), ks.end(), tried.begin(), tried.end(), std::back_inserter(fresh)); ks.swap(fresh); }
    std::vector<Edge> found(ks.size());
    parfor((i64)ks.size(), [&](int w, i64 r) {
      size_t e = ks.size() - 1 - (size_t)r; int a = (int)(ks[e] >> 32), b = (int)(ks[e] & 0xffffffffu);
      std::shared_ptr<const Chain> ha, hb; const Chain &A = chain(rep(a), ha), &B = chain(rep(b), hb); Aln al;
      float z = score(A, B, W[w], al); found[e] = {b, z, 0, 0, cover(al.a, std::max(1, A.L)), cover(al.b, std::max(1, B.L))};
    }, 8);
    for (size_t e = 0; e < ks.size(); ++e) if (found[e].z > 0) {   // pairs without evidence count as zero and need no storage
      int a = (int)(ks[e] >> 32), b = (int)(ks[e] & 0xffffffffu); rows[a].push_back(found[e]); rows[b].push_back({a, found[e].z, 0, 0, found[e].fj, found[e].fi});
    }
    timing[7] += (double)ks.size();
    { std::vector<u64> u(tried.size() + ks.size()); std::merge(tried.begin(), tried.end(), ks.begin(), ks.end(), u.begin()); tried.swap(u); }
    parfor(m, [&](int, i64 g) { std::sort(rows[g].begin(), rows[g].end(), [](const Edge& x, const Edge& y) { return x.j < y.j; }); }, 64);
    lap(3); pool(); 
    if (round == 0) parfor(m, [&](int w, i64 g) {
      auto parts = uncovered(rows[g], L[rep((int)g)]); if (parts.empty()) return;
      Encoded e; load(in, orig[rep((int)g)], e.c); encode_chain(e, F[w], Bm[w]); std::vector<std::pair<float, i32>> c;
      for (auto& p : parts) { candidates(e, (int)g, cfg.ncand, sw[w], c, p.first, p.second); for (auto& x : c) mine[g].push_back(pkey((int)g, x.second)); }
    }, 4);
    if (round < cfg.rounds) parfor(m, [&](int w, i64 g) {
      std::vector<i32> p; std::vector<float> ps; propose(basis, rows[g], view(rows[g]), (int)g, -1, 4 * share(cfg.nexp, L[rep((int)g)]), pw[w], m, p, ps);
      int left = share(cfg.nexp, L[rep((int)g)]);
      for (i32 j : p) { u64 k = pkey((int)g, j); if (left > 0 && !std::binary_search(tried.begin(), tried.end(), k)) { mine[g].push_back(k); --left; } }
    }, 16);
    lap(4);
  }
  // Rows of the graph follow the records. Pairs whose pooled evidence is not positive are dropped.
  row_off.assign((size_t)m + 1, pos); std::vector<char> buf; i64 start = pos;
  for (int g = 0; g < m; ++g) {
    for (auto& e : rows[g]) if (e.s > 0) { const char* p = (const char*)&e; buf.insert(buf.end(), p, p + sizeof(Edge)); pos += (i64)sizeof(Edge); }
    row_off[g + 1] = pos;
    if (buf.size() > ((size_t)16 << 20) || g == m - 1) { pwrite_all(store.fd, buf.data(), buf.size(), start); start = pos; buf.clear(); }
  }
  // Tail: everything that stays resident.
  Writer w; std::vector<double> bv(Basis::SIZE); basis.get(bv.data());
  w.put<i32>(n); w.put<i32>(m); w.vec(bv); w.vec(L); w.vec(orig); w.vec(mem_off); w.vec(mem); w.vec(shift); w.vec(store.off); w.vec(row_off);
  w.vec(idx.order); w.vec(idx.blen); w.vec(idx.base); w.vec(idx.codes); w.vec(idx.len); w.vec(std::vector<char>(names.begin(), names.end()));
  pwrite_all(store.fd, w.buf.data(), w.buf.size(), pos);
  if (::ftruncate(store.fd, pos + (i64)w.buf.size()) != 0) throw std::runtime_error("truncate failed");
  u64 hdr[HEADER / 8] = {MAGIC, (u64)pos, (u64)w.buf.size()}; pwrite_all(store.fd, hdr, sizeof hdr, 0);
  lap(5);
}

inline void DB::open(const std::string& path) {
  store.fd = ::open(path.c_str(), O_RDONLY);
  if (store.fd < 0) throw std::runtime_error("cannot open " + path);
  struct stat st; if (::fstat(store.fd, &st) != 0) throw std::runtime_error("cannot stat " + path);
  auto bad = [&] { throw std::runtime_error("not a valid structure database: " + path); };
  if (st.st_size < HEADER) bad();
  u64 hdr[HEADER / 8]; pread_all(store.fd, hdr, sizeof hdr, 0);
  if (hdr[0] != MAGIC || hdr[1] > (u64)st.st_size || hdr[2] != (u64)st.st_size - hdr[1]) bad();
  std::vector<char> buf((size_t)hdr[2]); pread_all(store.fd, buf.data(), buf.size(), (i64)hdr[1]);
  Reader r{buf.data(), buf.data() + buf.size()}; i32 a, b; std::vector<double> bv; std::vector<char> nm;
  r.get(a); r.get(b); n = a; m = b; r.vec(bv); r.vec(L); r.vec(orig); r.vec(mem_off); r.vec(mem); r.vec(shift); r.vec(store.off); r.vec(row_off);
  r.vec(idx.order); r.vec(idx.blen); r.vec(idx.base); r.vec(idx.codes); r.vec(idx.len); r.vec(nm); names.assign(nm.begin(), nm.end()); idx.n = m;
  if (n < 0 || m < 0 || m > n || bv.size() != Basis::SIZE) bad();
  for (double x : bv) if (!std::isfinite(x)) bad();
  basis.set(bv.data());
  const size_t N = (size_t)n, Mm = (size_t)m;
  auto steps = [&](const auto& v, i64 lo, i64 hi) { if (v.empty() || v.front() != lo || v.back() != hi) bad(); for (size_t i = 1; i < v.size(); ++i) if (v[i] < v[i - 1]) bad(); };
  auto once = [&](const std::vector<i32>& v, int hi) { std::vector<char> s((size_t)hi, 0); for (i32 x : v) { if (x < 0 || x >= hi || s[x]) bad(); s[x] = 1; } };
  if (L.size() != N || orig.size() != N || mem.size() != N || shift.size() != N || mem_off.size() != Mm + 1 || store.off.size() != N + 1 || row_off.size() != Mm + 1) bad();
  if (idx.order.size() != Mm || idx.len.size() != Mm || idx.blen.size() != (Mm + LN - 1) / LN || idx.base.size() != idx.blen.size() + 1) bad();
  steps(mem_off, 0, n); for (int g = 0; g < m; ++g) if (mem_off[g] == mem_off[g + 1]) bad();
  steps(row_off, store.off.back(), (i64)hdr[1]); steps(store.off, HEADER, row_off.front()); once(orig, n); once(mem, n); once(idx.order, m);
  for (i32 d : shift) if (d < -(1 << 24) || d > (1 << 24)) bad();
  for (size_t i = 0; i < N; ++i) if (L[i] < 0 || rec_bytes(L[i]) != (size_t)(store.off[i + 1] - store.off[i])) bad();
  for (size_t g = 0; g < Mm; ++g) if ((row_off[g + 1] - row_off[g]) % (i64)sizeof(Edge)) bad();
  if (idx.base[0] != 0) bad();
  for (size_t q = 0; q < idx.blen.size(); ++q) if (idx.blen[q] < 0 || idx.base[q + 1] - idx.base[q] != idx.blen[q]) bad();
  if (idx.codes.size() != (size_t)idx.base.back() * PM * LN) bad();
  for (u8 c : idx.codes) if (c >= PK) bad();
  for (size_t g = 0; g < Mm; ++g) if (idx.len[g] != (L[rep((int)g)] + SBLK - 1) / SBLK) bad();
  prepare();
}

// One query against the frozen database. Nothing here depends on other queries.
inline void DB::query(const Input& in, int i, int hide, int K, double emax, bool detail, SearchWork& W, Result& res) const {
  res = Result(); double t0 = now(); auto lap = [&](int k) { double t = now(); W.tm[k] += t - t0; t0 = t; };
  Encoded q; load(in, i, q.c); if (q.c.L == 0 || m == 0 || K <= 0) return;
  encode_chain(q, W.F, W.Bm); lap(0);
  // Hiding the sole member of a group hides the group. In a larger group the next member stands in for a hidden
  // representative, so that the query is never aligned with the hidden entry.
  int hg = -1, sub = -1;
  if (hide >= 0) for (int g = 0; g < m && hg < 0 && sub < 0; ++g) if (rep(g) == hide) (mem_off[g + 1] - mem_off[g] == 1 ? hg : sub) = g;
  auto lead = [&](int g) { return mem[mem_off[g] + (g == sub)]; };
  std::vector<std::pair<float, i32>> cand; candidates(q, hg, share(cfg.qcand, q.c.L), W.sw, cand); lap(1);
  struct Found { Edge e; Aln al; std::vector<Edge> row; }; std::vector<Found> f;
  std::vector<char> seen((size_t)m, 0);
  auto align = [&](int g) {
    seen[g] = 1; Found x; std::shared_ptr<const Chain> h; const Chain& B = chain(lead(g), h); ++W.pairs;
    float z = score(q.c, B, W.aw, x.al); if (!(z > 0)) return;
    x.e = {g, z, z, 0, cover(x.al.a, q.c.L), cover(x.al.b, B.L)};
    size_t nb = (size_t)(row_off[g + 1] - row_off[g]); x.row.resize(nb / sizeof(Edge)); if (nb) pread_all(store.fd, x.row.data(), nb, row_off[g]);
    for (auto& e : x.row) if (e.j < 0 || e.j >= m) throw std::runtime_error("corrupt graph row");
    f.push_back(std::move(x));
  };
  for (auto& c : cand) align(c.second);
  std::vector<Edge> R; std::vector<Pooled> o;
  auto view = [&](int k) { return std::make_pair((const Edge*)f[k].row.data(), (const Edge*)f[k].row.data() + f[k].row.size()); };
  // Proposals continue while the partners of confirmed relatives look like relatives too, so a query with many
  // relatives is given more alignments than one with none. Neither K nor emax enters: they only cut the list.
  bool first = true;
  while (true) {
    R.clear(); for (auto& x : f) R.push_back(x.e);
    restart(basis, m, R);
    for (int it = 0; it < PASSES; ++it) { pool_row(basis, R, view, -1, hg, W.pw, o, m); for (size_t k = 0; k < R.size(); ++k) { R[k].s = o[k].s; R[k].w = link_weight(basis, m, o[k].t); } }
    if (first) {
      first = false; size_t had = f.size();
      for (auto& p : uncovered(R, q.c.L)) { candidates(q, hg, cfg.qcand, W.sw, cand, p.first, p.second); for (auto& c : cand) if (!seen[c.second]) align(c.second); }
      if (f.size() != had) continue;
    }
    if ((int)f.size() >= cfg.qmax) break;
    std::vector<i32> p; std::vector<float> ps; propose(basis, R, view, -1, hg, (int)m, W.pw, m, p, ps); int done = 0; size_t had = f.size();
    for (size_t k = 0; k < p.size() && done < cfg.qexp; ++k) { if (!(n * null_tail(basis, ps[k]) <= cfg.qstop)) break; if (!seen[p[k]]) { align(p[k]); ++done; } }
    if (!done || f.size() == had) break;
  }
  lap(2);
  for (auto& v : o) v.t = v.s;   // hits are ranked and tested by the pooled score; the null of a mean is no wider than that of one pair
  // Hits, best first. Every member of a group gets its own alignment and score, which can exceed that of the
  // representative, so groups are resolved in full before emax and K cut the list.
  struct Out { double t; i32 i; float z; Aln al; }; std::vector<Out> out;
  for (size_t k = 0; k < f.size(); ++k) {
    const int g = f[k].e.j, l = lead(g); const double t = o[k].t;
    for (int a = mem_off[g]; a < mem_off[g + 1]; ++a) {
      const int e = mem[a]; if (e == hide || e == l) continue;
      std::shared_ptr<const Chain> h; const Chain& B = chain(e, h); Aln al, known;
      for (size_t r = 0; r < f[k].al.a.size(); ++r) { int j = f[k].al.b[r] + shift[l] - shift[e]; if (j >= 0 && j < B.L) { known.a.push_back(f[k].al.a[r]); known.b.push_back(j); } }
      float z = score(q.c, B, W.aw, al, nullptr, &known); ++W.pairs;
      if (z > 0) out.push_back({t + o[k].gain * (double)(z - f[k].e.z), e, z, std::move(al)});
    }
    out.push_back({t, l, f[k].e.z, std::move(f[k].al)});
  }
  std::stable_sort(out.begin(), out.end(), [](const Out& a, const Out& b) { return a.t != b.t ? a.t > b.t : a.i < b.i; });
  for (auto& x : out) {
    Hit h{}; h.evalue = n * null_tail(basis, x.t); if (!(h.evalue <= emax) || (int)res.hits.size() >= K) break;
    std::shared_ptr<const Chain> c; const Chain& B = chain(x.i, c);
    h.target = orig[x.i]; h.len = B.L; h.score = x.t; h.bits = bits(basis, x.t); h.pair = x.z; measure(q.c, B, x.al, detail, h);
    for (i32& r : x.al.a) r = q.c.src[r];
    res.hits.push_back(h); res.a.push_back(std::move(x.al.a)); res.b.push_back(std::move(x.al.b));
  }
  lap(3);
}

}  // namespace s3
