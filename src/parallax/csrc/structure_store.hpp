// Structure search: disk-backed target store. Records are read on demand with pread; only a bounded cache is resident.
#pragma once
#include "structure_descriptor.hpp"
#include <fcntl.h>
#include <unistd.h>
#include <list>
#include <unordered_map>

namespace s3 {

struct Writer {
  std::vector<char> buf;
  template <class T> void put(const T& v) { const char* p = (const char*)&v; buf.insert(buf.end(), p, p + sizeof(T)); }
  template <class T> void vec(const std::vector<T>& v) { put<u64>(v.size()); const char* p = (const char*)v.data(); if (!v.empty()) buf.insert(buf.end(), p, p + v.size() * sizeof(T)); }
};
struct Reader {
  const char* p; const char* end;
  void need(size_t n) const { if ((size_t)(end - p) < n) throw std::runtime_error("truncated database file"); }
  template <class T> void get(T& v) { need(sizeof(T)); std::memcpy((void*)&v, p, sizeof(T)); p += sizeof(T); }
  template <class T> void vec(std::vector<T>& v) { u64 n; get(n); if (n > (u64)(end - p) / sizeof(T)) throw std::runtime_error("truncated database file"); v.resize(n); if (n) std::memcpy((void*)v.data(), p, n * sizeof(T)); p += n * sizeof(T); }
};

inline void pwrite_all(int fd, const void* b, size_t n, i64 off) {
  const char* p = (const char*)b;
  while (n) { ssize_t w = ::pwrite(fd, p, n, off); if (w <= 0) throw std::runtime_error("write failed"); p += w; n -= (size_t)w; off += w; }
}
inline void pread_all(int fd, void* b, size_t n, i64 off) {
  char* p = (char*)b;
  while (n) { ssize_t r = ::pread(fd, p, n, off); if (r <= 0) throw std::runtime_error("read failed"); p += r; n -= (size_t)r; off += r; }
}
inline void drop_cache(int fd, i64 off, i64 n) {
#if defined(POSIX_FADV_DONTNEED)
  posix_fadvise(fd, off, n, POSIX_FADV_DONTNEED);
#else
  (void)fd; (void)off; (void)n;
#endif
}

// Record layout: L | background mean, sd | reading[4] | frame, origin f64 | ca[L*3] f32 | side chain[L*3] | aa[L] | cut[L] | desc[L*ND] | bias[L] f32
// | core axis[L*3] f32 | its weight[L] f32
inline size_t rec_bytes(int L) { return 124 + (size_t)L * (12 + 3 + 2 + ND + 4 + 12 + 4); }
inline void pack(const Chain& c, std::vector<char>& b) {
  b.resize(rec_bytes(c.L)); char* p = b.data(); i32 L = c.L;
  auto cp = [&](const void* s, size_t n) { if (n) std::memcpy(p, s, n); p += n; };
  cp(&L, 4); cp(&c.bg_mean, 4); cp(&c.bg_sd, 4); cp(c.reading, 16); cp(c.frame, 72); cp(c.origin, 24); cp(c.ca.data(), (size_t)L * 12); cp(c.cba.data(), (size_t)L * 3); cp(c.aa.data(), L); cp(c.cut.data(), L); cp(c.desc.data(), (size_t)L * ND); cp(c.bias.data(), (size_t)L * 4); cp(c.n.data(), (size_t)L * 12); cp(c.nw.data(), (size_t)L * 4);
}
inline void unpack(const char* p, Chain& c) {
  i32 L; std::memcpy(&L, p, 4); std::memcpy(&c.bg_mean, p + 4, 4); std::memcpy(&c.bg_sd, p + 8, 4); std::memcpy(c.reading, p + 12, 16); std::memcpy(c.frame, p + 28, 72); std::memcpy(c.origin, p + 100, 24); p += 124; c.L = L;
  auto cp = [&](auto& v, size_t n) { v.resize(n); size_t nb = n * sizeof(v[0]); if (nb) std::memcpy(v.data(), p, nb); p += nb; };
  cp(c.ca, L); cp(c.cba, (size_t)L * 3); cp(c.aa, L); cp(c.cut, L);
  for (auto& a : c.aa) a = std::min<u8>(a, 20);
  for (auto& v : c.ca) if (!(std::fabs(v.x) < 1e10f && std::fabs(v.y) < 1e10f && std::fabs(v.z) < 1e10f)) throw std::runtime_error("corrupt record");
  cp(c.desc, (size_t)L * ND); cp(c.bias, L);
  cp(c.n, L); cp(c.nw, L);
  for (auto& v : c.n) if (!(std::fabs(v.x) <= 2 && std::fabs(v.y) <= 2 && std::fabs(v.z) <= 2)) throw std::runtime_error("corrupt record");
  for (float v : c.nw) if (!(v >= 0 && v <= 1)) throw std::runtime_error("corrupt record");
}
inline size_t chain_bytes(const Chain& c) { return (size_t)c.L * (12 * 5 + 4 + 2 + ND + 4) + (c.blk.col.size() + c.blk.box.size() + c.blk.idx.size()) * 4 + sizeof(Chain) + 256; }

static_assert(sizeof(V3) == 12, "V3 layout");

struct Store {
  int fd = -1;
  std::vector<i64> off;   // record offsets; off[n] = end
  size_t budget = (size_t)256 << 20;
  static constexpr int SH = 16;
  using Lru = std::list<std::pair<int, std::shared_ptr<const Chain>>>;
  struct Shard { std::mutex mu; Lru lru; std::unordered_map<int, Lru::iterator> map; size_t used = 0; };
  Shard sh[SH];
  ~Store() { if (fd >= 0) ::close(fd); }
  std::shared_ptr<const Chain> get(int i) {
    Shard& s = sh[i % SH];
    {
      std::lock_guard<std::mutex> lk(s.mu);
      auto it = s.map.find(i);
      if (it != s.map.end()) { s.lru.splice(s.lru.begin(), s.lru, it->second); return it->second->second; }
    }
    size_t nb = (size_t)(off[i + 1] - off[i]); std::vector<char> b(nb);
    pread_all(fd, b.data(), nb, off[i]);
    i32 len = -1; if (nb >= 4) std::memcpy(&len, b.data(), 4);
    if (len < 0 || rec_bytes(len) != nb) throw std::runtime_error("corrupt record");
    { float v[6]; std::memcpy(v, b.data() + 4, 24); bool ok = std::isfinite(v[0]) && v[1] > 0 && std::isfinite(v[1]); for (int k = 2; k < 6; ++k) ok = ok && v[k] >= 0 && v[k] <= 1; if (!ok) throw std::runtime_error("corrupt record"); }
    auto c = std::make_shared<Chain>(); unpack(b.data(), *c); derive(*c, false);
    size_t cb = chain_bytes(*c), lim = budget / SH;
    std::lock_guard<std::mutex> lk(s.mu);
    auto it = s.map.find(i); if (it != s.map.end()) return it->second->second;
    if (cb <= lim) {
      s.lru.emplace_front(i, c); s.map[i] = s.lru.begin(); s.used += cb;
      while (s.used > lim && s.lru.size() > 1) { auto& e = s.lru.back(); s.used -= chain_bytes(*e.second); s.map.erase(e.first); s.lru.pop_back(); }
    }
    return c;
  }
};

}  // namespace s3
