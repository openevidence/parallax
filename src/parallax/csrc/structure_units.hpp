// Structure search: independently inherited stretches of a chain.
//
// A chain made of several domains has a separate family of relatives for each. Two stretches of a chain are
// treated as separate units when the relatives found on one stretch alone, and unrelated to those found on the
// other alone, outweigh the relatives that span both or tie the two sides together by more than one voice.
//
// An alignment is then judged against the length of the units it occupies, and the few residues by which it
// spills into a neighbouring unit are not counted as coverage.
#pragma once
#include "structure_pool.hpp"

namespace s3 {

constexpr int DOMAIN_MIN = 50;   // residues in the shortest unit
constexpr u64 WHOLE = ~(u64)0;

inline u64 bins(int lo, int hi) { return (lo >= 64 ? 0 : WHOLE << lo) & (hi >= 64 ? WHOLE : ((u64)1 << hi) - 1); }
inline int low_bit(u64 x) { return __builtin_ctzll(x); }

// Units of a chain, as the set of bins at which a unit after the first begins. Zero: the chain is one unit.
using Cuts = u64;

// How fully mask f occupies the stretches A and B, relative to the one it occupies more densely.
inline void sides(u64 f, u64 A, u64 B, double na, double nb, double& a, double& b) {
  a = popcount64(f & A) / na; b = popcount64(f & B) / nb; const double top = std::max(a, b);
  if (top > 0) { a /= top; b /= top; }
}

struct Anchor { u64 f; float w; i32 id; };   // coverage of one relative, its link weight, and a handle for `link`

// link(i, j): weight of the link between the relatives i and j.
template <class Link> Cuts split_units(const std::vector<Anchor>& an, int lo, int hi, int least, Link& link) {
  if (hi - lo < 2 * least) return 0;
  double best = 1; int at = -1; bool left = true;   // the evidence below cannot exceed this one
  for (int s = lo + least; s <= hi - least; ++s) {
    const u64 A = bins(lo, s), B = bins(s, hi); const double na = s - lo, nb = hi - s;
    double el = 0, er = 0, x = 0;
    for (const Anchor& k : an) { double a, b; sides(k.f, A, B, na, nb, a, b); const double c = std::min(a, b); el += k.w * (a - c); er += k.w * (b - c); x += k.w * c; }
    const double v = std::min(el, er) - x;
    if (v > best) { best = v; at = s; left = el < er; }
  }
  if (at < 0) return 0;
  const u64 A = bins(lo, at), B = bins(at, hi);
  std::vector<std::pair<i32, double>> weak, strong; double v = 0;
  for (const Anchor& k : an) {
    double a, b; sides(k.f, A, B, at - lo, hi - at, a, b); if (!left) std::swap(a, b);
    v -= k.w * std::min(a, b);
    if (a > b) weak.push_back({k.id, k.w * (a - b)}); else if (b > a) strong.push_back({k.id, k.w * (b - a)});
  }
  double total = 0; for (auto& s : strong) total += s.second;
  v -= 1;   // one voice for keeping the chain whole, as each pair keeps one voice of its own in the pooled score
  for (auto& k : weak) { double tied = 0; for (auto& s : strong) tied += s.second * link(k.first, s.first); tied /= total; v += k.second * (1 - 2 * tied); }
  if (!(v > 0)) return 0;
  return ((u64)1 << at) | split_units(an, lo, at, least, link) | split_units(an, at, hi, least, link);
}

template <class Link> Cuts find_units(const std::vector<Anchor>& an, int L, Link link) {
  if (L < 2 * DOMAIN_MIN || an.size() < 2) return 0;
  return split_units(an, 0, 64, (int)(((i64)DOMAIN_MIN * 64 + L - 1) / L), link);
}

// The units that mask f occupies: those it covers more than half as densely as the one it covers best.
inline u64 occupied(Cuts c, u64 f) {
  if (!c || !f) return WHOLE;
  double top = 0;
  auto each = [&](auto g) { int lo = 0; for (u64 r = c;; r &= r - 1) { const int hi = r ? low_bit(r) : 64; const u64 u = bins(lo, hi); g(u, (double)popcount64(f & u) / (hi - lo)); if (!r) break; lo = hi; } };
  each([&](u64, double d) { top = std::max(top, d); });
  u64 o = 0; each([&](u64 u, double d) { if (2 * d > top) o |= u; });
  return o;
}
inline int unit_length(int L, u64 o) { return o == WHOLE ? L : std::max(1, (int)(((i64)L * popcount64(o) + 32) / 64)); }

}  // namespace s3
