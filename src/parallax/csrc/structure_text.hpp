// Structure search: reader for PDB and mmCIF text. It reads the same chains as _structure_io.py, which remains
// the reference: text outside the plain forms handled here is declined and read there.
#pragma once
#include "structure_common.hpp"
#include <string_view>
#include <unordered_map>

namespace s3 {
namespace text {

using SV = std::string_view;
struct Decline {};

constexpr u8 SKIP = 255, UNKNOWN = 20;

inline bool blank(char c) { return c == ' ' || c == '\t'; }
inline SV strip(SV s) { size_t a = 0, b = s.size(); while (a < b && blank(s[a])) ++a; while (b > a && blank(s[b - 1])) --b; return s.substr(a, b - a); }
inline SV cut(SV s, size_t a, size_t b) { a = std::min(a, s.size()); return s.substr(a, std::min(b, s.size()) - a); }
inline char lower(char c) { return c >= 'A' && c <= 'Z' ? (char)(c + 32) : c; }
inline char upper(char c) { return c >= 'a' && c <= 'z' ? (char)(c - 32) : c; }
inline bool starts(SV s, SV p) { return s.size() >= p.size() && s.compare(0, p.size(), p) == 0; }
inline bool istarts(SV s, SV p) { if (s.size() < p.size()) return false; for (size_t i = 0; i < p.size(); ++i) if (lower(s[i]) != p[i]) return false; return true; }
inline bool iequal(SV s, SV p) { return s.size() == p.size() && istarts(s, p); }
inline bool digit(char c) { return c >= '0' && c <= '9'; }

// Residue names and their codes; SKIP for solvent and nucleotides.
struct Names {
  std::unordered_map<std::string, u8> code; std::vector<i16> three = std::vector<i16>(26 * 26 * 26, -1);
  static int slot(SV s) { if (s.size() != 3) return -1; int k = 0; for (char c : s) { c = upper(c); if (c < 'A' || c > 'Z') return -1; k = k * 26 + (c - 'A'); } return k; }
  explicit Names(SV t) {   // for each: name, tab, code in one byte, newline
    while (!t.empty()) {
      size_t k = t.find('\t'); if (k == SV::npos || k + 2 >= t.size()) throw std::runtime_error("invalid residue table");
      int s = slot(t.substr(0, k)); if (s >= 0) three[s] = (u8)t[k + 1]; else code[std::string(t.substr(0, k))] = (u8)t[k + 1];
      t.remove_prefix(k + 3);
    }
  }
  // -1 when the name is not listed.
  int find(SV s, std::string& buf) const {
    int k = slot(s); if (k >= 0) return three[k];
    if (code.empty()) return -1;
    buf.assign(s.data(), s.size()); for (char& c : buf) c = upper(c);
    auto it = code.find(buf); return it == code.end() ? -1 : it->second;
  }
};

// A plain decimal number. With at most 15 digits both operands are exact, so the one division rounds correctly.
inline double decimal(SV s) {
  static const double P10[16] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15};
  s = strip(s); size_t i = 0; bool neg = false;
  if (i < s.size() && (s[i] == '-' || s[i] == '+')) neg = s[i++] == '-';
  u64 v = 0; int nd = 0, frac = 0; bool dot = false;
  for (; i < s.size(); ++i) {
    char c = s[i];
    if (digit(c)) { if (++nd > 15) throw Decline(); v = v * 10 + (u64)(c - '0'); frac += dot; }
    else if (c == '.' && !dot) dot = true;
    else throw Decline();
  }
  if (!nd) throw Decline();
  double x = (double)v / P10[frac];
  return neg ? -x : x;
}

inline int atom_of(SV s) {
  if (s.size() == 1) return s[0] == 'N' ? 0 : s[0] == 'C' ? 2 : -1;
  return s.size() == 2 && s[0] == 'C' && s[1] == 'A' ? 1 : -1;
}

struct Residue { u8 aa; u8 have; double x[9]; };
struct Strand { std::string id; std::vector<Residue> res; std::unordered_map<std::string, i32> at; std::string last; i32 last_at = -1; };

struct Model {
  std::vector<Strand> chains; std::string title, buf; size_t cur = 0;
  void add(SV id, const std::string& key, u8 aa, int atom, const double* x) {
    if (cur >= chains.size() || chains[cur].id != id) {
      cur = 0; while (cur < chains.size() && chains[cur].id != id) ++cur;
      if (cur == chains.size()) { chains.emplace_back(); chains[cur].id = std::string(id); }
    }
    Strand& c = chains[cur];
    if (c.last_at < 0 || c.last != key) {
      auto r = c.at.emplace(key, (i32)c.res.size());
      if (r.second) { Residue q; q.aa = aa; q.have = 0; std::fill(q.x, q.x + 9, std::numeric_limits<double>::quiet_NaN()); c.res.push_back(q); }
      c.last = key; c.last_at = r.first->second;
    }
    Residue& q = c.res[c.last_at];
    if (!(q.have >> atom & 1)) { q.have |= (u8)(1 << atom); std::memcpy(q.x + 3 * atom, x, 3 * sizeof(double)); }
  }
};

// Lines of plain ASCII text.
inline void lines_of(SV t, std::vector<SV>& out) {
  out.clear(); const char* p = t.data(); const char* end = p + t.size();
  unsigned char odd = 0;
  for (size_t i = 0; i < t.size(); ++i) { unsigned char c = (unsigned char)p[i]; odd |= (unsigned char)((c >= 127) | ((c < 32) & (c != '\n') & (c != '\t') & (c != '\r'))); }
  if (odd) throw Decline();
  while (p < end) {
    const char* e = (const char*)std::memchr(p, '\n', (size_t)(end - p)); const char* next = e ? e + 1 : end; if (!e) e = end;
    const char* z = e; if (z < end && z > p && z[-1] == '\r') --z;
    if (std::memchr(p, '\r', (size_t)(z - p))) throw Decline();
    out.emplace_back(p, (size_t)(z - p)); p = next;
  }
}

inline bool is_cif(const std::vector<SV>& L, bool named) {
  for (size_t i = 0; i < L.size() && i < 48; ++i) {
    SV s = strip(L[i]); if (s.empty() || s[0] == '#') continue;
    if (istarts(s, "data_") || istarts(s, "loop_") || istarts(s, "_atom_site.")) return true;
    SV r = cut(L[i], 0, 6);
    if (r == "ATOM  " || r == "HETATM" || r == "HEADER" || r == "TITLE " || r == "MODEL " || r == "REMARK" || r == "EXPDTA") return false;
  }
  return named;
}

inline void join(std::string& o, SV s) { if (s.empty()) return; if (!o.empty()) o += ' '; o.append(s.data(), s.size()); }

inline void read_pdb(const std::vector<SV>& L, const Names& N, Model& M) {
  bool model = false; std::string key;
  for (SV l : L) {
    SV r = cut(l, 0, 6);
    bool het = r == "HETATM";
    if (!het && r != "ATOM  ") {
      if (r == "MODEL ") { if (model) break; model = true; }
      else if (r == "ENDMDL") { if (model || !M.chains.empty()) break; }
      else if (r == "TITLE ") join(M.title, strip(cut(l, 10, 80)));
      continue;
    }
    if (l.size() < 54) continue;
    int a = atom_of(strip(l.substr(12, 4))); if (a < 0) continue;
    int c = N.find(strip(l.substr(17, 3)), M.buf);
    if (c == SKIP || (c < 0 && het)) continue;
    double x[3] = {decimal(l.substr(30, 8)), decimal(l.substr(38, 8)), decimal(l.substr(46, 8))};
    key.assign(l.data() + 22, 5);
    M.add(l.substr(21, 1), key, c < 0 ? UNKNOWN : (u8)c, a, x);
  }
}

inline void tokens_of(SV l, std::vector<SV>& o) {
  o.clear(); size_t i = 0, n = l.size();
  while (i < n) {
    while (i < n && blank(l[i])) ++i;
    if (i >= n) break;
    char q = l[i];
    if (q == '\'' || q == '"') {
      size_t a = ++i; while (i < n && !(l[i] == q && (i + 1 == n || blank(l[i + 1])))) ++i;
      o.push_back(l.substr(a, i - a)); ++i;
    } else { size_t a = i; while (i < n && !blank(l[i])) ++i; o.push_back(l.substr(a, i - a)); }
  }
}

inline bool unset(SV s) { return s == "." || s == "?"; }

inline void read_cif(const std::vector<SV>& L, const Names& N, Model& M) {
  static const char* const COLS[14] = {"group_PDB", "label_atom_id", "auth_atom_id", "label_comp_id", "auth_comp_id", "auth_asym_id", "label_asym_id", "auth_seq_id", "label_seq_id", "pdbx_PDB_ins_code", "pdbx_PDB_model_num", "Cartn_x", "Cartn_y", "Cartn_z"};
  const size_t n = L.size(); size_t i = 0; bool seen_model = false; SV model; std::vector<SV> tok; std::string key;
  auto skip_block = [&] { ++i; while (i < n && !starts(L[i], ";")) ++i; ++i; };
  while (i < n) {
    SV s = strip(L[i]);
    if (s.empty() || s[0] == '#') { ++i; continue; }
    if (s[0] == ';') { skip_block(); continue; }
    if (istarts(s, "_struct.title")) {
      SV rest = strip(s.substr(13));
      if (!rest.empty() && rest[0] != ';') {
        size_t a = 0, b = rest.size(); auto q = [](char c) { return c == '\'' || c == '"'; };
        while (a < b && q(rest[a])) ++a;
        while (b > a && q(rest[b - 1])) --b;
        M.title = std::string(rest.substr(a, b - a));
      } else if (i + 1 < n && starts(L[i + 1], ";")) {
        ++i; M.title.clear(); join(M.title, strip(L[i].substr(1))); ++i;
        while (i < n && !starts(L[i], ";")) join(M.title, strip(L[i++]));
      }
      ++i; continue;
    }
    if (!iequal(s, "loop_")) { ++i; continue; }
    ++i; int col[14]; std::fill(col, col + 14, -1); int nc = 0; bool atoms = true;
    while (i < n) {
      SV h = strip(L[i]);
      if (h.empty() || h[0] == '#') { ++i; continue; }
      if (h[0] != '_') break;
      if (!istarts(h, "_atom_site.")) atoms = false;
      else {
        SV c = strip(h.substr(11));
        for (int k = 0; k < 14; ++k) if (c == COLS[k]) col[k] = nc;
      }
      ++nc; ++i;
    }
    if (!nc || !atoms) continue;
    const int grp = col[0], at = col[1] >= 0 ? col[1] : col[2], comp = col[3] >= 0 ? col[3] : col[4], ach = col[5], lch = col[6], aseq = col[7], lseq = col[8], ins = col[9], mod = col[10];
    if (at < 0 || comp < 0 || col[11] < 0 || col[12] < 0 || col[13] < 0) continue;
    while (i < n) {
      SV l = L[i], r = strip(l);
      if (r.empty() || r[0] == '#') { ++i; continue; }
      if (r[0] == '_' || iequal(r, "loop_") || istarts(r, "data_")) break;
      if (r[0] == ';') { skip_block(); continue; }
      tokens_of(l, tok);
      if ((int)tok.size() < nc) throw Decline();
      ++i;
      if (mod >= 0) { if (!seen_model) { seen_model = true; model = tok[mod]; } else if (tok[mod] != model) continue; }
      SV g = grp >= 0 ? tok[grp] : SV("ATOM"); bool het = g == "HETATM";
      if (!het && g != "ATOM") continue;
      int a = atom_of(tok[at]); if (a < 0) continue;
      int c = N.find(tok[comp], M.buf);
      if (c == SKIP || (c < 0 && het)) continue;
      SV id = ach >= 0 && !unset(tok[ach]) ? tok[ach] : lch >= 0 ? tok[lch] : SV("A");
      SV sq = aseq >= 0 && !unset(tok[aseq]) ? tok[aseq] : lseq >= 0 ? tok[lseq] : SV("0");
      SV lb = lseq >= 0 && !unset(tok[lseq]) ? tok[lseq] : sq;
      SV ic = ins >= 0 && !unset(tok[ins]) ? tok[ins] : SV();
      if (sq.size() > 5 && !(sq.size() <= 9 && std::all_of(sq.begin(), sq.end(), digit))) throw Decline();   // the reference holds residue numbers in 32 bits
      double x[3] = {decimal(tok[col[11]]), decimal(tok[col[12]]), decimal(tok[col[13]])};
      key.assign(lb.data(), lb.size()); key += '\n'; key.append(sq.data(), sq.size()); key += '\n'; key.append(ic.data(), ic.size());
      M.add(id, key, c < 0 ? UNKNOWN : (u8)c, a, x);
    }
  }
}

// Nearest integer, ties to even, whatever the rounding mode.
inline double whole(double v) {
  double a = std::fabs(v), f = std::floor(a), r = a - f;
  if (r > 0.5 || (r == 0.5 && std::fmod(f, 2.0) != 0)) f += 1;
  return std::copysign(f, v);
}

// Chains of one file, centred as _structure_io._centred centres them.
struct Parsed { int chains = -1; std::string text; std::vector<i64> len; std::vector<double> origin; std::vector<float> xyz; std::vector<u8> aa; };

inline void parse(SV t, bool named_cif, int least, const Names& N, std::vector<SV>& L, Parsed& out) {
  try {
    lines_of(t, L); Model M;
    if (is_cif(L, named_cif)) read_cif(L, N, M); else read_pdb(L, N, M);
    out.text = M.title; out.text += '\n'; int k = 0;
    for (auto& c : M.chains) {
      int len = 0; for (auto& r : c.res) len += r.have >> 1 & 1;
      if (len < std::max(1, least)) continue;
      double o[3] = {0, 0, 0};
      for (auto& r : c.res) if (r.have & 2) for (int d = 0; d < 3; ++d) o[d] += r.x[3 + d];
      for (int d = 0; d < 3; ++d) {
        o[d] = whole(o[d] / len); out.origin.push_back(o[d]);
      }
      for (auto& r : c.res) if (r.have & 2) { out.aa.push_back(r.aa); for (int z = 0; z < 9; ++z) out.xyz.push_back((float)(r.x[z] - o[z % 3])); }
      out.len.push_back(len); SV id = strip(c.id); out.text.append(id.data(), id.size()); out.text += '\n'; ++k;
    }
    out.chains = k;
  } catch (Decline&) { out = Parsed(); }
}

}  // namespace text
}  // namespace s3
