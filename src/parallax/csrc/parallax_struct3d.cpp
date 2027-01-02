// Structure search: C interface.
#include "structure_engine.hpp"

using namespace s3;

namespace {
thread_local std::string g_err;
template <class F> int guard(F f) { try { f(); return 0; } catch (const std::exception& e) { g_err = e.what(); return -1; } }

// X holds natom atoms per residue; the CA is the second of several, or the only one.
Input input(const void* X, int f64, int natom, const double* org, const u8* aa, const u8* brk, const i64* off, int n) {
  if (natom < 1 || n < 0) throw std::runtime_error("invalid input shape");
  Input in; in.X.X = X; in.X.f64 = f64 != 0; in.X.stride = 3 * natom; in.X.ca_at = natom > 1 ? 3 : 0; in.org = org; in.aa = aa; in.brk = brk; in.off = off; in.n = n;
  DB::check(in); return in;
}
Basis basis_of(const double* v) { Basis b; b.set(v); return b; }
struct Batch { std::vector<Result> q; };
}  // namespace

extern "C" {
int s3_abi() { return 1; }
const char* s3_error() { return g_err.c_str(); }
void s3_threads(int t) { nthreads() = t > 0 ? t : (int)std::max(1u, std::thread::hardware_concurrency()); }
int s3_isa(int cap) { if (cap >= 0) isa_level() = std::min(isa_level(), cap); return isa_level(); }
i64 s3_basis_size() { return (i64)Basis::SIZE; }

void* s3_build(const char* path, const double* basis, const void* X, int f64, int natom, const double* org, const u8* aa, const u8* brk, const i64* off, int n, const char* names, i64 names_len) {
  std::unique_ptr<DB> d(new DB());
  if (guard([&] { d->build(input(X, f64, natom, org, aa, brk, off, n), basis_of(basis), names, (size_t)names_len, path); })) return nullptr;
  return d.release();
}
void* s3_open(const char* path) {
  std::unique_ptr<DB> d(new DB());
  if (guard([&] { d->open(path); })) return nullptr;
  return d.release();
}
void s3_close(void* h) { delete (DB*)h; }
int s3_size(void* h) { return ((DB*)h)->n; }
int s3_groups(void* h) { return ((DB*)h)->m; }
i64 s3_names(void* h, char* out) { auto& s = ((DB*)h)->names; if (out) std::memcpy(out, s.data(), s.size()); return (i64)s.size(); }
void s3_timing(void* h, double* t) { std::memcpy(t, ((DB*)h)->timing, sizeof(double) * 8); }
// Sequence of one entry, in input numbering; returns its length.
int s3_sequence(void* h, int i, u8* out) {
  DB* d = (DB*)h; int L = -1;
  if (guard([&] {
    if (i < 0 || i >= d->n) throw std::runtime_error("no such entry");
    const int c = d->inv[i]; L = d->L[c]; if (out) { auto p = d->store.get(c); std::memcpy(out, p->aa.data(), (size_t)L); }
  })) return -1;
  return L;
}

// hide[i] >= 0 removes that database entry from query i. Without detail the superposition measures are zero.
void* s3_search(void* h, const void* X, int f64, int natom, const double* org, const u8* aa, const u8* brk, const i64* off, int n, int K, double emax, int detail, const i32* hide, double* tm) {
  DB* d = (DB*)h; std::unique_ptr<Batch> r(new Batch());
  if (guard([&] {
    Input in = input(X, f64, natom, org, aa, brk, off, n); r->q.resize(n); std::vector<SearchWork> W(nthreads());
    parfor(n, [&](int w, i64 i) { int e = hide && hide[i] >= 0 && hide[i] < d->n ? d->inv[hide[i]] : -1; d->query(in, (int)i, e, K, emax, detail != 0, W[w], r->q[i]); });
    if (tm) for (int k = 0; k < 5; ++k) { tm[k] = 0; for (auto& w : W) tm[k] += k < 4 ? w.tm[k] : (double)w.pairs; }
  })) return nullptr;
  return r.release();
}
void s3_free(void* r) { delete (Batch*)r; }
i64 s3_count(void* r, i32* per_query, i64* aligned) {
  i64 n = 0, a = 0; auto& q = ((Batch*)r)->q;
  for (size_t i = 0; i < q.size(); ++i) { if (per_query) per_query[i] = (i32)q[i].hits.size(); n += (i64)q[i].hits.size(); for (auto& h : q[i].hits) a += h.nali; }
  if (aligned) *aligned = a;
  return n;
}
// f: 20 doubles a hit: score, evalue, bits, pair, tm(query), tm(target), rmsd, lddt, R[9], t[3];
// i: 8 integers a hit: target, length, qstart, qend, tstart, tend, identities, aligned. pa, pb: aligned residues.
void s3_fetch(void* r, double* f, i32* i, i32* pa, i32* pb) {
  for (auto& q : ((Batch*)r)->q) for (size_t k = 0; k < q.hits.size(); ++k) {
    const Hit& h = q.hits[k];
    for (double v : {h.score, h.evalue, h.bits, (double)h.pair, (double)h.tmq, (double)h.tmt, (double)h.rmsd, (double)h.lddt}) *f++ = v;
    for (float v : h.R) *f++ = v;
    for (double v : h.t) *f++ = v;
    for (i32 v : {h.target, h.len, h.qs, h.qe, h.ts, h.te, h.ident, h.nali}) *i++ = v;
    if (pa) for (size_t z = 0; z < q.a[k].size(); ++z) { *pa++ = q.a[k][z]; *pb++ = q.b[k][z]; }
  }
}

// Raw evidence, score and covered residues of chosen pairs between two sets of chains. No database is involved.
int s3_pairs(const double* basis, const void* X, int f64, int natom, const double* org, const u8* aa, const u8* brk, const i64* off, int n,
             const void* Y, int f642, int natom2, const double* org2, const u8* aa2, const u8* brk2, const i64* off2, int n2, const i32* pr, i64 m, float* out, u64* fp) {
  return guard([&] {
    DB d; d.basis = basis_of(basis); Input in[2] = {input(X, f64, natom, org, aa, brk, off, n), input(Y, f642, natom2, org2, aa2, brk2, off2, n2)}; std::vector<Encoded> E[2];
    for (i64 e = 0; e < m; ++e) if (pr[2 * e] < 0 || pr[2 * e] >= n || pr[2 * e + 1] < 0 || pr[2 * e + 1] >= n2) throw std::runtime_error("pair index out of range");
    for (int s = 0; s < 2; ++s) { E[s].resize(in[s].n); parfor(in[s].n, [&](int, i64 i) { std::vector<float> F, B; DB::load(in[s], (int)i, E[s][i].c); d.encode_chain(E[s][i], F, B); }, 8); }
    std::vector<Work> W(nthreads());
    parfor(m, [&](int w, i64 e) {
      const Chain &a = E[0][pr[2 * e]].c, &b = E[1][pr[2 * e + 1]].c; Aln al; float* o = out + e * (NCH + 1);
      o[NCH] = d.score(a, b, W[w], al, o); if (fp) { fp[2 * e] = cover(al.a, std::max(1, a.L)); fp[2 * e + 1] = cover(al.b, std::max(1, b.L)); }
    }, 16);
  });
}

// Raw descriptors, for fitting the basis: NF values for each residue (kind 0) or block of residues (kind 1),
// the NG values of the chain summary (kind 2), or the two torsion bins of each residue (kind 3). Call with out = nullptr for the number of rows.
i64 s3_descriptors(const void* X, int f64, int natom, const double* org, const u8* aa, const u8* brk, const i64* off, int n, int kind, float* out) {
  i64 rows = 0; const int wide = kind == 3 ? 2 : kind == 2 ? NG : NF;
  if (guard([&] {
    Input in = input(X, f64, natom, org, aa, brk, off, n); std::vector<std::vector<float>> F(n);
    parfor(n, [&](int, i64 i) {
      Chain c; DB::load(in, (int)i, c); if (kind == 3) { F[i].assign(c.rama.begin(), c.rama.end()); return; }
      derive(c); std::vector<float> f((size_t)c.L * NF); raw_desc(c, f.data());
      if (kind == 1) block_means(f.data(), c.L, F[i]); else if (!kind) F[i].swap(f);
      else { double g[NG]; chain_summary(c, f.data(), g); F[i].assign(g, g + NG); }
    }, 8);
    for (auto& f : F) { if (out) std::copy(f.begin(), f.end(), out + rows * wide); rows += (i64)f.size() / wide; }
  })) return -1;
  return rows;
}

#ifdef S3_ABLATION
int s3_option(const char* name, double v) {
  std::string k = name; Config& c = default_config(); AParams& a = default_aligner();
#define OPT(f) if (k == #f) { f = (std::remove_reference_t<decltype(f)>)v; return 0; }
  OPT(c.ncand) OPT(c.nexp) OPT(c.rounds) OPT(c.qcand) OPT(c.qexp) OPT(c.qmax) OPT(c.qstop)
  OPT(a.go) OPT(a.ge) OPT(a.waa) OPT(a.tok) OPT(a.tsc) OPT(a.d0) OPT(a.gap3) OPT(a.shift3) OPT(a.nseed) OPT(a.niter) OPT(a.nanch) OPT(a.tol)
#undef OPT
  return -1;
}
#endif
}
