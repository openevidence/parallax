// Structure search: database construction and search.
#pragma once
#include "structure_units.hpp"
#include "structure_store.hpp"
#include <sys/stat.h>

namespace s3 {

// Work per chain. These bound time, not the score of a pair.
struct Config {
  i32 ncand = 50;      // targets aligned per database entry after the scan
  double grow = 1;     // proposals followed per round of building, for each relative found so far
  i32 rounds = 2;      // of proposals while building
  i32 qcand = 32;      // targets considered per query after the scan
  i32 qexp = 24;       // alignments per round of proposals,
  i32 qmax = 1000;     // up to this many partners in all,
  double qstop = 1000; // while the next proposal is expected to reach this many chance matches (see mid_count)
};

// The library has one configuration. Builds for sensitivity studies define S3_ABLATION to change it.
inline Config& default_config() { static Config c; return c; }
inline AParams& default_aligner() { static AParams p; return p; }

struct Input { Coords X; const double* org; const u8* aa; const u8* brk; const i64* off; int n; };   // org: subtracted from X beforehand
struct Encoded { Chain c; std::vector<float> z; };  // z: block descriptors for the scan

constexpr u64 MAGIC = 0x3230424433535850ULL;  // "PXS3DB02"
constexpr i64 HEADER = 64;
inline u64 pkey(int a, int b) { return ((u64)(u32)std::min(a, b) << 32) | (u32)std::max(a, b); }

struct Hit {
  i32 target; i32 len;                    // input index of the database entry; its length
  double score, evalue, bits; float pair; // test statistic, and the score of the pair alone
  i32 qs, qe, ts, te, ident, nali;        // first and last aligned residue (0-based, inclusive)
  i32 skipped, opened;                    // residues left out inside the alignment on either side, and stretches of them
  float tmq, tmt, rmsd, lddt;             // these and the superposition only on request
  float R[9]; double t[3];                // moves the query, as given, onto the target, as given
};
struct Result { std::vector<Hit> hits; std::vector<i32> a, b; };   // aligned residues of all hits, end to end

struct SearchWork { ScanWork sw; Work aw; PoolWork pw; std::vector<float> F, Bm; double tm[4] = {0, 0, 0, 0}; i64 pairs = 0; };

constexpr int DOMAIN_MEAN = 150;  // residues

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
inline int identities(const Chain& A, const Chain& B, const Aln& al) { int n = 0; for (size_t q = 0; q < al.a.size(); ++q) n += A.aa[al.a[q]] == B.aa[al.b[q]] && A.aa[al.a[q]] < 20; return n; }
inline void measure(const Chain& A, const Aln& al, Hit& h) {
  int K = (int)al.a.size(); h.nali = K; h.ident = 0; if (!K) return;
  h.qs = A.src.empty() ? al.a[0] : A.src[al.a[0]]; h.qe = A.src.empty() ? al.a[K - 1] : A.src[al.a[K - 1]]; h.ts = al.b[0]; h.te = al.b[K - 1];
}
inline void measure(const Chain& A, const Chain& B, const Aln& al, bool detail, Hit& h) {
  int K = (int)al.a.size(); measure(A, al, h); if (!K) return;
  h.ident = identities(A, B, al);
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
  std::vector<Cuts> cuts;              // units of each group
  double N = 1;                        // mid_count(basis)
  double least = 0;                    // proposals expected below this score are not followed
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
    out.clear(); int nb = (b1 < 0 ? (int)q.z.size() / ND : b1) - b0; if (nb <= 0 || m == 0 || K <= 0) return;
    std::vector<i8> table; make_lut(basis.cb, q.z.data() + (size_t)b0 * ND, nb, table);
    scan(table.data(), nb, q.c.L, self, K, W, out);
  }
  // The same from the scan table of nb tokens of a chain of length len.
  void scan(const i8* table, int nb, int len, int self, int K, ScanWork& W, std::vector<std::pair<float, i32>>& out) const {
    using P = std::pair<float, i32>; auto before = [](const P& a, const P& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; };
    out.clear(); if (nb <= 0 || m == 0 || K <= 0) return;
    i16 o[LN]; float floor_ = 0, qq = qn(std::min(len, nb * SBLK));
    auto trim = [&] { if ((int)out.size() > K) { std::nth_element(out.begin(), out.begin() + K, out.end(), before); floor_ = out[K].first; out.resize(K); } };
    for (int b = 0; b < (int)idx.blen.size(); ++b) {
      scan_block(idx, b, table, nb, W, o);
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

  // Stretches of a chain whose coverage by relatives worth following is far below that of its strongest domain
  // (or whose unit in `cq` lacks unit-specific relatives), as token ranges. Scanned on their own so neither a
  // dominant domain nor full-length multi-domain paralogs hide smaller domains.
  std::vector<std::pair<int, int>> uncovered(const std::vector<Edge>& R, int L, Cuts cq = 0) const {
    double cov[64] = {0}, ucov[64] = {0};
    for (auto& e : R) {
      if (!(e.s > 0 && e.s >= least) || !e.fi) continue;
      const double w = std::max<double>(e.w, 1e-2);
      for (u64 x = e.fi; x; x &= x - 1) cov[low_bit(x)] += w;
      if (cq) {
        const u64 u = occupied(cq, e.fi);
        if (u && u != WHOLE) for (u64 x = e.fi & u; x; x &= x - 1) ucov[low_bit(x)] += w;
      }
    }
    const double top = *std::max_element(cov, cov + 64);
    if (!(top > 0)) return {};
    bool unit_ok[64]; std::fill(unit_ok, unit_ok + 64, true);
    if (cq) {
      const double utop = *std::max_element(ucov, ucov + 64);
      if (utop > 0) {
        int lo = 0;
        for (u64 r = cq;; r &= r - 1) {
          const int hi = r ? low_bit(r) : 64;
          double um = 0; for (int b = lo; b < hi; ++b) um = std::max(um, ucov[b]);
          for (int b = lo; b < hi; ++b) unit_ok[b] = (8.0 * um >= utop);
          if (!r) break;
          lo = hi;
        }
      }
    }
    std::vector<std::pair<int, int>> out;
    for (int b = 0; b < 64;) {
      if (8.0 * cov[b] >= top && unit_ok[b]) { ++b; continue; }
      int e = b; while (e < 64 && !(8.0 * cov[e] >= top && unit_ok[e])) ++e;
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
  float score(const Chain& a, const Chain& b, Work& W, Aln& al, float* o = nullptr, const Aln* known = nullptr, const Pose* start = nullptr) const {
    float e[NCH]; if (!o) o = e;
    correspond(a, b, W, al, o, known, start, ap);
    return al.a.empty() ? -std::numeric_limits<float>::infinity() : (float)pair_score(basis, o, a, b);
  }
  static void correspond(const Chain& a, const Chain& b, Work& W, Aln& al, float* o, const Aln* known, const Pose* start, const AParams& how) {
    if (swapped(a, b)) {
      Aln turned; if (known) { turned.a = known->b; turned.b = known->a; known = &turned; }
      Pose back; if (start) { back = inverse(*start); start = &back; }
      al = align_pair(b, a, how, W, o, known, start); std::swap(al.a, al.b); al.P = inverse(al.P);
    } else al = align_pair(a, b, how, W, o, known, start);
  }

  // Building has two stages. The input is read in the first only.
  void encode_all(const Input& in, const Basis& bs, const char* nm, size_t nm_len, const std::string& path);
  void link_all();
  std::vector<Ground> ground; std::vector<std::vector<i8>> lut;   // kept between the stages
  void open(const std::string& path);
  void query(const Input& in, int i, int hide, int K, double emax, int detail, bool pairs, SearchWork& W, Result& res) const;
  const Chain& chain(int i, std::shared_ptr<const Chain>& hold) const { hold = const_cast<Store&>(store).get(i); return *hold; }
  void prepare() {
    const double mc = mid_count(basis), md = std::max(1.0, (double)m);
    N = md; least = score_at(basis, std::max(md, mc), cfg.qstop);
    inv.resize(n); for (int k = 0; k < n; ++k) inv[orig[k]] = k;
    lnorm_.resize(m); for (int g = 0; g < m; ++g) lnorm_[g] = qn(L[rep(g)]);
  }
};

using Rows = std::vector<std::vector<Edge>>;
template <class T> void release(std::vector<T>& v) { std::vector<T>().swap(v); }

// Index of the first edge of a sorted row whose partner is not below j.
inline size_t edge_at(const std::vector<Edge>& r, int j) { return (size_t)(std::lower_bound(r.begin(), r.end(), (i32)j, [](const Edge& x, i32 v) { return x.j < v; }) - r.begin()); }
inline bool has_edge(const std::vector<Edge>& r, int j) { size_t k = edge_at(r, j); return k < r.size() && r[k].j == j; }

// A pair of groups a < b about to enter the graph.
struct Pair { i32 a, b; float z; u64 fa, fb; };

// Merge pairs, sorted by (a, b), into the rows of the graph. Each row is rebuilt once at its final size.
inline void insert_pairs(Rows& rows, const std::vector<Pair>& P) {
  const int m = (int)rows.size();
  std::vector<i64> lo(m + 1, 0), hi(m + 1, 0);   // pairs in which g is the lower, and the higher, member
  for (auto& p : P) { ++hi[p.a + 1]; ++lo[p.b + 1]; }
  for (int g = 0; g < m; ++g) { hi[g + 1] += hi[g]; lo[g + 1] += lo[g]; }
  std::vector<i64> at(lo.begin(), lo.end() - 1), from(P.size());
  for (size_t k = 0; k < P.size(); ++k) from[at[P[k].b]++] = (i64)k;
  parfor(m, [&](int, i64 g) {
    const size_t add = (size_t)(lo[g + 1] - lo[g] + hi[g + 1] - hi[g]); if (!add) return;
    std::vector<Edge>& r = rows[g]; std::vector<Edge> o; o.reserve(r.size() + add); size_t k = 0;
    auto put = [&](const Edge& e) { while (k < r.size() && r[k].j < e.j) o.push_back(r[k++]); o.push_back(e); };
    for (i64 q = lo[g]; q < lo[g + 1]; ++q) { const Pair& p = P[from[q]]; put({p.a, p.z, 0, 0, p.fb, p.fa}); }
    for (i64 q = hi[g]; q < hi[g + 1]; ++q) { const Pair& p = P[q]; put({p.b, p.z, 0, 0, p.fa, p.fb}); }
    o.insert(o.end(), r.begin() + k, r.end()); r.swap(o);
  }, 64);
}

inline void DB::encode_all(const Input& in, const Basis& bs, const char* nm, size_t nm_len, const std::string& path) {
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
  std::vector<i32> grp(n, -1); for (int g = 0; g < m; ++g) grp[rep(g)] = g;
  ground.resize(m); lut.resize(m);
  {
    std::vector<u8> all; std::vector<i64> off(1, 0);
    for (int c0 = 0; c0 < n; c0 += CH) {
      int c1 = std::min(n, c0 + CH); std::vector<std::vector<char>> rec(c1 - c0); std::vector<std::vector<u8>> tok(c1 - c0);
      parfor(c1 - c0, [&](int w, i64 r) {
        Encoded e; load(in, orig[c0 + r], e.c); encode_chain(e, F[w], Bm[w]); pack(e.c, rec[r]);
        const int g = grp[c0 + r]; if (g < 0) return;
        ground[g] = Ground(e.c);
        int nb = (int)e.z.size() / ND; auto& t = tok[r]; t.resize((size_t)nb * PM);
        for (int b = 0; b < nb; ++b) for (int k = 0; k < PM; ++k) t[(size_t)b * PM + k] = (u8)pq_assign(basis.cb, k, &e.z[(size_t)b * ND]);
        make_lut(basis.cb, e.z.data(), nb, lut[g]);
      }, 8);
      std::vector<char> buf; i64 start = pos;
      for (int r = 0; r < c1 - c0; ++r) {
        buf.insert(buf.end(), rec[r].begin(), rec[r].end()); pos += (i64)rec[r].size(); store.off[c0 + r + 1] = pos;
        if (grp[c0 + r] >= 0) { all.insert(all.end(), tok[r].begin(), tok[r].end()); off.push_back((i64)all.size() / PM); }
      }
      pwrite_all(store.fd, buf.data(), buf.size(), start); drop_cache(store.fd, start, pos - start);
    }
    idx.build(all, off);
  }
  lap(1);
}

inline void DB::link_all() {
  double t0 = now(); auto lap = [&](int k) { double t = now(); timing[k] += t - t0; t0 = t; };
  const int nt = nthreads(); i64 pos = store.off[n];
  // Scan tables for a second look at uncovered stretches wait behind the records, where the graph goes later.
  std::vector<i64> kept(m + 1, pos);
  for (int g = 0; g < m; ++g) kept[g + 1] = kept[g] + (cfg.rounds > 0 && L[rep(g)] >= DOMAIN_MIN ? (i64)lut[g].size() : 0);

  // Shortlist of every group. Each pair of groups is scanned once, with the shorter as the query, and its score
  // counts for the shortlists of both.
  struct Task { u64 key; i32 via; };   // a pair to align, and the relative through which it was proposed (or -1)
  std::vector<Task> tasks; std::vector<ScanWork> sw(nt);
  {
    using P = std::pair<float, i32>; auto before = [](const P& a, const P& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; };
    std::vector<std::vector<P>> top(m); std::vector<float> floor_(m, 0.f); std::vector<i32> K(m);
    for (int g = 0; g < m; ++g) K[g] = share(cfg.ncand, L[rep(g)]);
    auto trim = [&](int g) { auto& o = top[g]; if ((int)o.size() > K[g]) { std::nth_element(o.begin(), o.begin() + K[g], o.end(), before); floor_[g] = o[K[g]].first; o.resize(K[g]); } };
    auto offer = [&](int g, int t, i16 o) { const float v = o / SSCALE * std::min(lnorm_[g], lnorm_[t]); if (v >= floor_[g]) { top[g].push_back({v, t}); if ((int)top[g].size() > 4 * K[g] + 32) trim(g); } };
    const int nbk = (int)idx.blen.size(), SLAB = std::max(1, std::min(nbk, (int)(((i64)1 << 25) / ((i64)std::max(1, m) * LN))));
    std::vector<i16> buf((size_t)m * SLAB * LN);
    for (int c0 = 0; c0 < nbk; c0 += SLAB) {
      const int c1 = std::min(nbk, c0 + SLAB), width = (c1 - c0) * LN, last = std::min(m, c1 * LN);
      parfor(last, [&](int w, i64 s) {
        const int g = idx.order[s], sb = (int)s / LN, nq = (int)(lut[g].size() / (PM * PK)); i16* row = &buf[(size_t)s * width];
        for (int b = std::max(c0, sb); b < c1; ++b) {
          i16* o = row + (b - c0) * LN;
          if (nq) scan_block(idx, b, lut[g].data(), nq, sw[w], o); else std::fill(o, o + LN, 0);
          if (b == sb) std::fill(o, o + (s % LN) + 1, 0);
          for (int l = 0; l < LN && b * LN + l < m; ++l) if (o[l] > 0) offer(g, idx.order[b * LN + l], o[l]);
        }
      }, 8);
      parfor(std::min(width, m - c0 * LN), [&](int, i64 c) {
        const int ts = c0 * LN + (int)c, t = idx.order[ts];
        for (int s = 0; s < ts; ++s) { const i16 o = buf[(size_t)s * width + c]; if (o > 0) offer(t, idx.order[s], o); }
      }, 16);
    }
    for (int g = 0; g < m; ++g) { trim(g); for (auto& x : top[g]) tasks.push_back({pkey(g, x.second), -1}); }
  }
  {
    std::vector<i8> buf; i64 start = pos;
    for (int g = 0; g < m; ++g) {
      if (kept[g + 1] > kept[g]) buf.insert(buf.end(), lut[g].begin(), lut[g].end());
      release(lut[g]);
      if (buf.size() > ((size_t)16 << 20) || (g == m - 1 && !buf.empty())) { pwrite_all(store.fd, buf.data(), buf.size(), start); start += (i64)buf.size(); buf.clear(); }
    }
  }
  release(lut); lap(2);

  Rows rows(m); std::vector<Work> W(nt); std::vector<PoolWork> pw(nt);
  auto view = [&](const std::vector<Edge>& R) { return [&rows, &R](int k) { auto& r = rows[R[k].j]; return std::make_pair((const Edge*)r.data(), (const Edge*)r.data() + r.size()); }; };
  std::vector<i32> upper(m, 0);   // first edge of each row whose partner is above the row's own group
  auto pool = [&](int passes) {
    parfor(m, [&](int, i64 g) { restart(basis, N, rows[g]); }, 64);
    std::vector<i64> at(m + 1, 0); for (int g = 0; g < m; ++g) at[g + 1] = at[g] + (i64)rows[g].size() - upper[g];
    std::vector<std::pair<float, float>> next(at[m]); std::vector<std::vector<Pooled>> o(nt);
    for (int it = 0; it < passes; ++it) {
      parfor(m, [&](int w, i64 g) {
        sweep(basis, rows[g], view(rows[g]), (int)g, upper[g], pw[w], m, o[w]);
        for (size_t k = upper[g]; k < rows[g].size(); ++k) next[at[g] + k - upper[g]] = {o[w][k].s, link_weight(basis, N, o[w][k].t)};
      }, 8);
      // both directions of an edge take the value computed for the lower index
      parfor(m, [&](int, i64 g) {
        auto& r = rows[g];
        for (int k = upper[g]; k < (int)r.size(); ++k) {
          const auto& v = next[at[g] + k - upper[g]]; auto& q = rows[r[k].j]; Edge& y = q[edge_at(q, (int)g)];
          r[k].s = y.s = v.first; r[k].w = y.w = v.second;
        }
      }, 64);
    }
  };

  // What was measured for each pair, in the order of the upper halves of the rows, kept while units are being
  // found and superpositions are handed on.
  struct Measured { float o[NCH]; u64 fa, fb; i32 pose; };
  std::vector<Measured> seen; std::vector<i64> base(m + 1, 0); std::vector<Pose> poses;
  cuts.assign(m, 0);
  auto measured = [&](int a, int b) -> const Measured& { if (a > b) std::swap(a, b); return seen[base[a] + (i64)edge_at(rows[a], b) - upper[a]]; };
  auto pose_of = [&](int a, int b) { const Pose& P = poses[measured(a, b).pose]; return a < b ? P : inverse(P); };
  auto whole = [&](const Measured& x, int a, int b) { return (float)pair_score(basis, x.o, L[rep(a)], L[rep(b)], ground[a], ground[b]); };

  // Judge every pair against the units it occupies.
  auto settle = [&] {
    parfor(m, [&](int, i64 g) {
      for (int k = upper[g]; k < (int)rows[g].size(); ++k) {
        Edge& x = rows[g][k]; Edge& y = rows[x.j][edge_at(rows[x.j], (int)g)]; const Measured& s = seen[base[g] + k - upper[g]];
        x.z = y.z = whole(s, (int)g, x.j); x.w = y.w = link_weight(basis, N, x.z); x.fi = y.fj = s.fa; x.fj = y.fi = s.fb;
      }
    }, 64);
    parfor(m, [&](int, i64 g) {
      const int Lg = L[rep((int)g)]; if (Lg < 2 * DOMAIN_MIN) return;
      std::vector<Anchor> an; for (auto& e : rows[g]) if (e.w > WMIN) an.push_back({e.fi, e.w, e.j});
      cuts[g] = find_units(an, Lg, [&](int i, int j) { size_t k = edge_at(rows[i], j); return k < rows[i].size() && rows[i][k].j == j ? (double)rows[i][k].w : 0.0; });
    }, 8);
    parfor(m, [&](int, i64 g) {
      for (int k = upper[g]; k < (int)rows[g].size(); ++k) {
        Edge& x = rows[g][k]; if (!cuts[g] && !cuts[x.j]) continue;
        const Measured& s = seen[base[g] + k - upper[g]]; const u64 ua = occupied(cuts[g], s.fa), ub = occupied(cuts[x.j], s.fb);
        if (ua == WHOLE && ub == WHOLE) continue;
        Edge& y = rows[x.j][edge_at(rows[x.j], (int)g)];
        x.z = y.z = (float)pair_score(basis, s.o, unit_length(L[rep((int)g)], ua), unit_length(L[rep(x.j)], ub), ground[g], ground[x.j]);
        x.fi = y.fj = s.fa & ua; x.fj = y.fi = s.fb & ub;
      }
    }, 64);
  };

  std::vector<u64> barren;   // pairs aligned without evidence, sorted; they count as zero and have no edge
  std::vector<i32> ntried(m, 0);
  auto tried = [&](int g, int j) { return has_edge(rows[g], j) || std::binary_search(barren.begin(), barren.end(), pkey(g, j)); };
  auto index_rows = [&] { for (int g = 0; g < m; ++g) { upper[g] = (i32)edge_at(rows[g], g); base[g + 1] = base[g] + (i64)rows[g].size() - upper[g]; } };

  for (int round = 0; round <= cfg.rounds; ++round) {
    // One task per pair. A proposed pair starts from the superposition through its relative, that of the lower end if both proposed it.
    std::stable_sort(tasks.begin(), tasks.end(), [](const Task& x, const Task& y) { return x.key != y.key ? x.key < y.key : (x.via >= 0) > (y.via >= 0); });
    tasks.erase(std::unique(tasks.begin(), tasks.end(), [](const Task& x, const Task& y) { return x.key == y.key; }), tasks.end());
    tasks.erase(std::remove_if(tasks.begin(), tasks.end(), [&](const Task& x) { return tried((int)(x.key >> 32), (int)(x.key & 0xffffffffu)); }), tasks.end());
    timing[7] += (double)tasks.size();
    const bool onward = round < cfg.rounds;
    struct Done { float o[NCH]; float z; u64 fa, fb; Pose P; };
    std::vector<Pair> fresh; std::vector<Measured> more; std::vector<u64> none;
    const size_t STEP = (size_t)1 << 16; std::vector<Done> done(std::min(STEP, tasks.size()));
    fresh.reserve(tasks.size()); more.reserve(tasks.size()); if (onward) poses.reserve(poses.size() + tasks.size());
    for (size_t beg = 0; beg < tasks.size(); beg += STEP) {
      const size_t end = std::min(tasks.size(), beg + STEP);
      parfor((i64)(end - beg), [&](int w, i64 r) {
        const size_t e = end - 1 - (size_t)r; const Task& t = tasks[e]; const int a = (int)(t.key >> 32), b = (int)(t.key & 0xffffffffu);
        std::shared_ptr<const Chain> ha, hb; const Chain &A = chain(rep(a), ha), &B = chain(rep(b), hb); Aln al; Done& d = done[e - beg];
        if (t.via >= 0) { const Pose P = then(pose_of(a, t.via), pose_of(t.via, b)); d.z = score(A, B, W[w], al, d.o, nullptr, &P); }
        else d.z = score(A, B, W[w], al, d.o);
        d.fa = cover(al.a, std::max(1, A.L)); d.fb = cover(al.b, std::max(1, B.L)); d.P = al.P;
      }, 8);
      for (size_t e = beg; e < end; ++e) {
        const Done& d = done[e - beg]; const int a = (int)(tasks[e].key >> 32), b = (int)(tasks[e].key & 0xffffffffu);
        ++ntried[a]; ++ntried[b];
        if (!(d.z > 0)) { none.push_back(tasks[e].key); continue; }
        fresh.push_back({a, b, d.z, d.fa, d.fb}); Measured x{}; std::memcpy(x.o, d.o, sizeof x.o); x.fa = d.fa; x.fb = d.fb; x.pose = -1;
        if (onward) { x.pose = (i32)poses.size(); poses.push_back(d.P); }
        more.push_back(x);
      }
    }
    release(done); release(tasks);
    if (!onward) release(poses);
    { std::vector<u64> u(barren.size() + none.size()); std::merge(barren.begin(), barren.end(), none.begin(), none.end(), u.begin()); barren.swap(u); }
    release(none);
    {   // merged from the back, in place
      size_t q = fresh.size(), o = seen.size() + q; seen.reserve(o); seen.resize(o);
      for (int g = m - 1; g >= 0 && q > 0; --g) {
        for (i64 k = base[g + 1] - 1; k >= base[g]; --k) {
          const int j = rows[g][upper[g] + (k - base[g])].j;
          while (q > 0 && fresh[q - 1].a == g && fresh[q - 1].b > j) seen[--o] = more[--q];
          seen[--o] = seen[k];
        }
        while (q > 0 && fresh[q - 1].a == g) seen[--o] = more[--q];
      }
    }
    release(more); insert_pairs(rows, fresh); release(fresh); index_rows();
    lap(3); settle();
    if (!onward) break;
    pool(PASSES);
    std::vector<std::vector<Task>> mine(m);
    if (round == 0) parfor(m, [&](int w, i64 g) {
      auto parts = uncovered(rows[g], L[rep((int)g)], cuts[g]); if (parts.empty()) return;
      std::vector<i8> table((size_t)(kept[g + 1] - kept[g])); pread_all(store.fd, table.data(), table.size(), kept[g]); std::vector<std::pair<float, i32>> c;
      for (auto& p : parts) { scan(table.data() + (size_t)p.first * PM * PK, p.second - p.first, L[rep((int)g)], (int)g, cfg.ncand, sw[w], c); for (auto& x : c) mine[g].push_back({pkey((int)g, x.second), -1}); }
    }, 4);
    // Each relative found so far earns its share of further proposals, so effort follows the size of a family.
    parfor(m, [&](int w, i64 g) {
      double mass = 0; for (auto& e : rows[g]) mass += e.w;
      int left = (int)std::ceil(cfg.grow * mass); if (left <= 0) return;
      std::vector<Proposal> p; propose(basis, rows[g], view(rows[g]), (int)g, -1, left + ntried[g], pw[w], m, p, false);
      for (auto& x : p) if (left > 0 && !tried((int)g, x.j)) { mine[g].push_back({pkey((int)g, x.j), rows[g][x.via].j}); --left; }
    }, 16);
    { size_t total = 0; for (auto& v : mine) total += v.size(); tasks.reserve(total); }
    for (auto& v : mine) { tasks.insert(tasks.end(), v.begin(), v.end()); release(v); }
    lap(4);
  }
  release(seen); release(W); release(ground);

  // Complete the graph: pairs never compared that the relatives on either side outweigh are inferred, by the
  // rule a query follows. One pass of pooling is enough to choose them.
  pool(1);
  {
    std::vector<std::vector<Pair>> mine(m);
    parfor(m, [&](int w, i64 g) {
      double mass = 0; for (auto& e : rows[g]) mass += e.w;
      if (mass < OUTWEIGH) return;
      std::vector<Proposal> p; propose(basis, rows[g], view(rows[g]), (int)g, -1, m, pw[w], m, p, true, nullptr, least);
      for (auto& x : p) {
        if (!inferable(x) || tried((int)g, x.j)) continue;
        mine[g].push_back(g < x.j ? Pair{(i32)g, x.j, x.z, x.fi, x.fj} : Pair{x.j, (i32)g, x.z, x.fj, x.fi});
      }
    }, 8);
    std::vector<Pair> all; { size_t total = 0; for (auto& v : mine) total += v.size(); all.reserve(total); }
    for (auto& v : mine) { all.insert(all.end(), v.begin(), v.end()); release(v); }
    std::stable_sort(all.begin(), all.end(), [](const Pair& x, const Pair& y) { return x.a != y.a ? x.a < y.a : x.b < y.b; });
    size_t c = 0;
    for (size_t i = 0; i < all.size();) {   // proposed from both ends: the mean of the two
      size_t j = i; double z = 0; while (j < all.size() && all[j].a == all[i].a && all[j].b == all[i].b) z += all[j++].z;
      all[c] = all[i]; all[c++].z = (float)(z / (double)(j - i)); i = j;
    }
    all.resize(c); insert_pairs(rows, all); index_rows();
  }
  release(barren);
  pool(PASSES); release(pw); lap(4);
  // Rows of the graph follow the records. Pairs whose pooled evidence is not positive are dropped.
  row_off.assign((size_t)m + 1, pos); std::vector<char> buf; i64 start = pos;
  for (int g = 0; g < m; ++g) {
    for (auto& e : rows[g]) if (e.s > 0) { const char* p = (const char*)&e; buf.insert(buf.end(), p, p + sizeof(Edge)); pos += (i64)sizeof(Edge); }
    row_off[g + 1] = pos;
    if (buf.size() > ((size_t)16 << 20) || g == m - 1) { pwrite_all(store.fd, buf.data(), buf.size(), start); start = pos; buf.clear(); }
  }
  // Tail: everything that stays resident.
  Writer w; std::vector<double> bv(Basis::SIZE); basis.get(bv.data());
  w.put<i32>(n); w.put<i32>(m); w.vec(bv); w.vec(L); w.vec(orig); w.vec(mem_off); w.vec(mem); w.vec(shift); w.vec(store.off); w.vec(row_off); w.vec(cuts);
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
  if (hdr[0] == 0x3130424433535850ULL) throw std::runtime_error(path + " was built by an earlier version; build it again with parallax makedb");
  if (hdr[0] != MAGIC || hdr[1] > (u64)st.st_size || hdr[2] != (u64)st.st_size - hdr[1]) bad();
  std::vector<char> buf((size_t)hdr[2]); pread_all(store.fd, buf.data(), buf.size(), (i64)hdr[1]);
  Reader r{buf.data(), buf.data() + buf.size()}; i32 a, b; std::vector<double> bv; std::vector<char> nm;
  r.get(a); r.get(b); n = a; m = b; r.vec(bv); r.vec(L); r.vec(orig); r.vec(mem_off); r.vec(mem); r.vec(shift); r.vec(store.off); r.vec(row_off); r.vec(cuts);
  r.vec(idx.order); r.vec(idx.blen); r.vec(idx.base); r.vec(idx.codes); r.vec(idx.len); r.vec(nm); names.assign(nm.begin(), nm.end()); idx.n = m;
  if (n < 0 || m < 0 || m > n || bv.size() != Basis::SIZE) bad();
  for (double x : bv) if (!std::isfinite(x)) bad();
  basis.set(bv.data());
  const size_t N = (size_t)n, Mm = (size_t)m;
  auto steps = [&](const auto& v, i64 lo, i64 hi) { if (v.empty() || v.front() != lo || v.back() != hi) bad(); for (size_t i = 1; i < v.size(); ++i) if (v[i] < v[i - 1]) bad(); };
  auto once = [&](const std::vector<i32>& v, int hi) { std::vector<char> s((size_t)hi, 0); for (i32 x : v) { if (x < 0 || x >= hi || s[x]) bad(); s[x] = 1; } };
  if (L.size() != N || orig.size() != N || mem.size() != N || shift.size() != N || mem_off.size() != Mm + 1 || store.off.size() != N + 1 || row_off.size() != Mm + 1 || cuts.size() != Mm) bad();
  for (Cuts c : cuts) if (c & 1) bad();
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
// detail: 0 scores only, 1 with alignments, 2 with superposition measures as well. Without `pairs` the aligned
// residues themselves are left out.
inline void DB::query(const Input& in, int i, int hide, int K, double emax, int detail, bool pairs, SearchWork& W, Result& res) const {
  res = Result(); double t0 = now(); auto lap = [&](int k) { double t = now(); W.tm[k] += t - t0; t0 = t; };
  Encoded q; load(in, i, q.c); if (q.c.L == 0 || m == 0 || K <= 0) return;
  encode_chain(q, W.F, W.Bm); lap(0);
  // Hiding the sole member of a group hides the group. In a larger group the next member stands in for a hidden
  // representative, so that the query is never aligned with the hidden entry.
  int hg = -1, sub = -1;
  if (hide >= 0) for (int g = 0; g < m && hg < 0 && sub < 0; ++g) if (rep(g) == hide) (mem_off[g + 1] - mem_off[g] == 1 ? hg : sub) = g;
  auto lead = [&](int g) { return mem[mem_off[g] + (g == sub)]; };
  std::vector<std::pair<float, i32>> cand; candidates(q, hg, share(cfg.qcand, q.c.L), W.sw, cand); lap(1);

  struct Found { Edge e; Aln al; std::vector<Edge> row; i32 id = 0; float z0 = 0, o[NCH] = {0}; u64 fi = 0, fj = 0; Ground g; };
  std::vector<Found> f;
  std::vector<char> seen((size_t)m, 0);
  const Ground gq(q.c);
  auto align = [&](int g) {
    seen[g] = 1; Found x; std::shared_ptr<const Chain> h; const Chain& B = chain(lead(g), h); ++W.pairs;
    float z = score(q.c, B, W.aw, x.al, x.o); if (!(z > 0)) return;
    x.e = {g, z, z, 0, cover(x.al.a, q.c.L), cover(x.al.b, B.L)}; x.id = identities(q.c, B, x.al); x.g = Ground(B);
    x.fi = x.e.fi; x.fj = x.e.fj; x.z0 = z;
    size_t nb = (size_t)(row_off[g + 1] - row_off[g]); x.row.resize(nb / sizeof(Edge)); if (nb) pread_all(store.fd, x.row.data(), nb, row_off[g]);
    for (auto& e : x.row) if (e.j < 0 || e.j >= m) throw std::runtime_error("corrupt graph row");
    f.push_back(std::move(x));
  };
  for (auto& c : cand) if (!seen[c.second]) align(c.second);

  std::vector<Edge> R; std::vector<Pooled> o; std::vector<Proposal> p;
  Cuts cq_cur = 0;
  auto view = [&](int k) { return std::make_pair((const Edge*)f[k].row.data(), (const Edge*)f[k].row.data() + f[k].row.size()); };
  auto settle = [&] {
    Cuts cq = 0;
    if (q.c.L >= 2 * DOMAIN_MIN) {
      std::vector<Anchor> an;
      for (size_t k = 0; k < f.size(); ++k) {
        const int lb = L[lead(f[k].e.j)];
        if ((i64)f[k].id * 10 >= 9 * (i64)std::max(q.c.L, lb)) continue;  // self / near-identical copy, as in link_all
        float w = link_weight(basis, N, f[k].z0);
        if (w > WMIN) an.push_back({f[k].fi, w, (i32)k});
      }
      cq = find_units(an, q.c.L, [&](int a, int b) {
        auto& r = f[a].row; const i32 j = f[b].e.j; auto it = std::lower_bound(r.begin(), r.end(), j, [](const Edge& x, i32 v) { return x.j < v; });
        return it != r.end() && it->j == j ? (double)it->w : 0.0; });
    }
    cq_cur = cq;
    for (auto& x : f) {
      const u64 ua = occupied(cq, x.fi), ub = occupied(cuts[x.e.j], x.fj);
      x.e.fi = x.fi & ua; x.e.fj = x.fj & ub;
      x.e.z = ua == WHOLE && ub == WHOLE ? x.z0 : (float)pair_score(basis, x.o, unit_length(q.c.L, ua), unit_length(L[lead(x.e.j)], ub), gq, x.g);
    }
  };

  // Proposals continue while the partners of confirmed relatives look like relatives too, so a query with many
  // relatives is followed further than one with none. Every candidate is aligned directly; neither K nor emax enters
  // until the list is cut.
  std::vector<std::pair<int, int>> seen_spans;
  int uncov_pass = 0;
  while (true) {
    settle();
    R.clear(); for (auto& x : f) R.push_back(x.e);
    restart(basis, N, R);
    plan(R, view, hg, W.pw, m);
    for (int it = 0; it < PASSES; ++it) { pool_pass(basis, R, W.pw, o); for (size_t k = 0; k < R.size(); ++k) { R[k].s = o[k].s; R[k].w = link_weight(basis, N, o[k].t); } }
    if (uncov_pass < 2) {
      ++uncov_pass; size_t before_u = f.size();
      for (auto& s : uncovered(R, q.c.L, cq_cur)) {
        bool dup_sp = false; for (auto& pr : seen_spans) if (pr == s) { dup_sp = true; break; }
        if (dup_sp) continue;
        seen_spans.push_back(s);
        candidates(q, hg, cfg.qcand, W.sw, cand, s.first, s.second);
        for (auto& c : cand) if (!seen[c.second]) align(c.second);
      }
      if (f.size() > before_u) continue;
    }
    if ((int)f.size() >= cfg.qmax) break;
    propose(basis, R, view, -1, hg, m, W.pw, m, p, false, nullptr, least);
    int done = 0; size_t had = f.size();
    for (auto& x : p) {
      if (done >= cfg.qexp || (int)f.size() >= cfg.qmax) break;
      if (seen[x.j]) continue;
      align(x.j); ++done;
    }
    if (f.size() == had) break;
  }
  lap(2);
  for (auto& x : f) release(x.row);
  for (auto& v : o) v.t = v.s;   // hits are ranked and tested by the pooled score; the null of a mean is no wider than that of one pair

  // Hits, best first. Every member of a near-copy group gets its own alignment and score, which can exceed that of
  // the representative, so groups are resolved in full before emax and K cut the list.
  struct Out { double t; i32 i; float z; i32 k; Aln al; i32 id; }; std::vector<Out> out;
  auto moved = [&](const Aln& al, int from, int to) {
    Aln r; for (size_t k = 0; k < al.a.size(); ++k) { int j = al.b[k] + shift[from] - shift[to]; if (j >= 0 && j < L[to]) { r.a.push_back(al.a[k]); r.b.push_back(j); } }
    return r;
  };
  for (size_t k = 0; k < f.size(); ++k) {
    const int g = f[k].e.j, l = lead(g); const double t = o[k].t;
    for (int a = mem_off[g]; a < mem_off[g + 1]; ++a) {
      const int e = mem[a]; if (e == hide) continue;
      if (e == l) { out.push_back({t, e, f[k].e.z, (i32)k, Aln(), f[k].id}); continue; }
      std::shared_ptr<const Chain> h; const Chain& B = chain(e, h); Aln al, known = moved(f[k].al, l, e);
      float z = score(q.c, B, W.aw, al, nullptr, &known); ++W.pairs;
      if (z > 0) { i32 id = identities(q.c, B, al); out.push_back({t + o[k].gain * (double)(z - f[k].z0), e, z, -1, std::move(al), id}); }
    }
  }
  auto before = [](const Out& a, const Out& b) { return a.t != b.t ? a.t > b.t : a.i < b.i; };
  if ((int)out.size() > K) { std::nth_element(out.begin(), out.begin() + K, out.end(), before); out.resize(K); }
  std::sort(out.begin(), out.end(), before);
  for (auto& x : out) {
    Hit h{}; h.evalue = n * null_tail(basis, x.t); if (!(h.evalue <= emax)) break;
    h.target = orig[x.i]; h.len = L[x.i]; h.score = x.t; h.bits = bits(basis, x.t); h.pair = x.z;
    if (detail > 0) {
      Aln al = x.k < 0 ? std::move(x.al) : f[x.k].al;
      if (detail > 1) { std::shared_ptr<const Chain> c; measure(q.c, chain(x.i, c), al, true, h); }
      else { measure(q.c, al, h); h.ident = x.id; }
      for (i32& r : al.a) r = q.c.src[r];
      for (size_t k = 1; k < al.a.size(); ++k) {
        const i32 da = al.a[k] - al.a[k - 1] - 1, db = al.b[k] - al.b[k - 1] - 1;
        h.skipped += da + db; h.opened += (da > 0) + (db > 0);
      }
      if (pairs) { res.a.insert(res.a.end(), al.a.begin(), al.a.end()); res.b.insert(res.b.end(), al.b.begin(), al.b.end()); }
    }
    res.hits.push_back(h);
  }
  lap(3);
}

}  // namespace s3
