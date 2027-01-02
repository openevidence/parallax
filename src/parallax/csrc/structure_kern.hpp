// Structure search: kernels over residue blocks. Included once per instruction set with S3_V, S3_K and S3_FN set.

// Sum over probes of the best match (1 - d2/R2)^2 * ((1+cos t)/2)^2 of each. Probes: 6 columns of stride pc.
S3_FN float S3_K(quick)(const float* c, int cap, const float* bx, int nb, int bcap, const float* pr, int pc, int np, float inv, float r2) {
  typedef S3_V V; typedef V::F F;
  const float *X = c, *Y = c + cap, *Z = c + 2 * cap, *TX = c + 3 * cap, *TY = c + 4 * cap, *TZ = c + 5 * cap;
  const F I = V::set(inv), one = V::set(1.f), half = V::set(0.5f), zero = V::set(0.f), R2 = V::set(r2);
  float tot = 0;
  for (int p = 0; p < np; ++p) {
    const F px = V::set(pr[p]), py = V::set(pr[pc + p]), pz = V::set(pr[2 * pc + p]), tx = V::set(pr[3 * pc + p]), ty = V::set(pr[4 * pc + p]), tz = V::set(pr[5 * pc + p]);
    F best = zero;
    for (int b0 = 0; b0 < nb; b0 += V::W) {
      F ex = V::max(V::sub(V::abs(V::sub(px, V::load(bx + b0))), V::load(bx + 3 * bcap + b0)), zero);
      F ey = V::max(V::sub(V::abs(V::sub(py, V::load(bx + bcap + b0))), V::load(bx + 4 * bcap + b0)), zero);
      F ez = V::max(V::sub(V::abs(V::sub(pz, V::load(bx + 2 * bcap + b0))), V::load(bx + 5 * bcap + b0)), zero);
      u32 m = V::bits(V::gt(R2, V::add(V::add(V::mul(ex, ex), V::mul(ey, ey)), V::mul(ez, ez))));
      for (; m; m &= m - 1) {
        for (int i = (b0 + __builtin_ctz(m)) * 16, e = i + 16; i < e; i += V::W) {
          F dx = V::sub(px, V::load(X + i)), dy = V::sub(py, V::load(Y + i)), dz = V::sub(pz, V::load(Z + i));
          F u = V::max(V::sub(one, V::mul(V::add(V::add(V::mul(dx, dx), V::mul(dy, dy)), V::mul(dz, dz)), I)), zero);
          F o = V::add(half, V::mul(half, V::add(V::add(V::mul(tx, V::load(TX + i)), V::mul(ty, V::load(TY + i))), V::mul(tz, V::load(TZ + i)))));
          best = V::max(V::mul(V::mul(u, u), V::mul(o, o)), best);
        }
      }
    }
    tot += V::hmax(best);
  }
  return tot;
}

// One row of the seeding table: ((bias_a + bias_b + <a,b>) * scale + seq[j]) * temper.
S3_FN void S3_K(seedrow)(const i16* a, const i16* b, int stride, const float* bb, float ba, float sc, float st, const float* q0, const float* q1, float tsc, int n, float* row) {
  typedef S3_V V; typedef V::F F;
  const F A = V::set(ba), C = V::set(sc), T = V::set(st), R = V::set(tsc);
  for (int j = 0; j < n; j += V::W) {
    F d = V::mul(V::idot(a, b + 2 * j, stride), C);
    F v = V::mul(V::add(V::add(A, V::load(bb + j)), d), T);
    v = V::add(V::add(v, V::load(q0 + j)), V::load(q1 + j));
    V::store(row + j, V::mul(v, R));
  }
}

// Local alignment with affine gaps along anti-diagonals. Cell (i, j) lies at S[(i + j) * pitch + i].
// buf: 7 rows of `len` floats. Returns the best score; ties go to the first cell in row order.
S3_FN float S3_K(swfull)(const float* S, u8* T, i64 pitch, int m, int n, float* buf, int len, float go, float ge, int* bi, int* bj) {
  typedef S3_V V; typedef V::F F; typedef V::M M;
  const F GO = V::set(go), GE = V::set(ge), zero = V::set(0.f);
  float* H[3] = {buf + 1, buf + len + 1, buf + 2 * len + 1};
  float* E[2] = {buf + 3 * len + 1, buf + 4 * len + 1};
  float* G[2] = {buf + 5 * len + 1, buf + 6 * len + 1};
  for (int r = 0; r < 3; ++r) for (int i = -1; i < len - 1; ++i) H[r][i] = 0;
  for (int r = 0; r < 2; ++r) for (int i = -1; i < len - 1; ++i) { E[r][i] = -1e9f; G[r][i] = -1e9f; }
  float best = 0; int ci = -1, cj = -1;
  for (int d = 0; d < m + n - 1; ++d) {
    const int i0 = d - n + 1 > 0 ? d - n + 1 : 0, i1 = (d < m - 1 ? d : m - 1) + 1;
    const float *hp = H[(d + 2) % 3], *hd = H[(d + 1) % 3], *ep = E[(d + 1) & 1], *fp = G[(d + 1) & 1];
    float *hc = H[d % 3], *ec = E[d & 1], *fc = G[d & 1];
    const float* s = S + d * pitch; u8* tr = T + d * pitch;
    F mx = zero;
    for (int i = i0; i < i1; i += V::W) {
      F left = V::load(hp + i), up = V::load(hp + i - 1), dg = V::load(hd + i - 1);
      F e1 = V::sub(V::load(ep + i), GE), e2 = V::sub(left, GO); M me = V::gt(e1, e2); F e = V::max(e1, e2);
      F f1 = V::sub(V::load(fp + i - 1), GE), f2 = V::sub(up, GO); M mf = V::gt(f1, f2); F f = V::max(f1, f2);
      F h = V::add(dg, V::load(s + i));
      M m2 = V::gt(e, h); h = V::max(e, h);
      M m3 = V::gt(f, h); h = V::max(f, h);
      M mz = V::ge(zero, h); h = V::max(h, zero);
      V::store(hc + i, h); V::store(ec + i, e); V::store(fc + i, f);
      V::bytes(tr + i, me, mf, m2, m3, mz);
      mx = V::max(h, mx);
    }
    float v = V::hmax(mx);
    if (v >= best && v > 0) for (int i = i0; i < i1; ++i) if (hc[i] > best || (hc[i] == best && i < ci)) { best = hc[i]; ci = i; cj = d - i; }
  }
  *bi = ci; *bj = cj; return best;
}

// Contact excess of aligned residue q with the aligned residues after it, summed over both directions and both
// chains, for the blocks of 16 listed in bl. G: 28 columns of stride cap: position and tangent in A and in B,
// core axis and binormal in A and in B, then nw in A and B and index in A and B. acc: 16 fixed partial sums.
S3_FN void S3_K(contact)(const float* G, int cap, const i32* bq, const i32* br, int nb, float tol, float R2, float* acc) {
  typedef S3_V V; typedef V::F F;
#define COL(c) (G + (size_t)(c) * cap)
#define A_(c) V::set(COL(c)[q])
#define B_(c) V::load(COL(c) + r)
#define DOT(a, b, c_, x, y, z) V::add(V::add(V::mul(a, x), V::mul(b, y)), V::mul(c_, z))
#define SQ(a) V::mul(a, a)
#define DF(a, b) SQ(V::sub(a, b))
  const F one = V::set(1.f), eps = V::set(1e-3f), tenth = V::set(0.1f), half = V::set(0.5f), T = V::set(tol), T4 = V::set(4.f * tol), zero = V::set(0.f);
  const F c144 = V::set(144.f), c4 = V::set(4.f), iR = V::set(1.f / R2), RR = V::set(R2);
  for (int e = 0; e < nb; ++e) {
    const int q = bq[e];
    const F x0 = A_(0), y0 = A_(1), z0 = A_(2), x1 = A_(6), y1 = A_(7), z1 = A_(8);
    const F tix = A_(3), tiy = A_(4), tiz = A_(5), tjx = A_(9), tjy = A_(10), tjz = A_(11);
    const F nix = A_(12), niy = A_(13), niz = A_(14), bix = A_(15), biy = A_(16), biz = A_(17);
    const F njx = A_(18), njy = A_(19), njz = A_(20), bjx = A_(21), bjy = A_(22), bjz = A_(23);
    const F f0 = V::set(COL(24)[q] * COL(25)[q]), i0 = A_(26), i1 = A_(27);
    for (int o = 0; o < 16; o += V::W) {
      const int r = br[e] + o;
      F ux = V::sub(B_(0), x0), uy = V::sub(B_(1), y0), uz = V::sub(B_(2), z0);
      F vx = V::sub(B_(6), x1), vy = V::sub(B_(7), y1), vz = V::sub(B_(8), z1);
      F da2 = DOT(ux, uy, uz, ux, uy, uz), db2 = DOT(vx, vy, vz, vx, vy, vz);
      F sa = V::sub(B_(26), i0), sb = V::sub(B_(27), i1);
      V::M ma = V::band(V::gt(RR, da2), V::ge(sa, c4)), mb = V::band(V::gt(RR, db2), V::ge(sb, c4));
      if (!V::bits(V::bor(ma, mb))) continue;
      F da = V::sqrt(da2), db = V::sqrt(db2), ia = V::div(one, V::add(da, eps)), ib = V::div(one, V::add(db, eps));
      ux = V::mul(ux, ia); uy = V::mul(uy, ia); uz = V::mul(uz, ia); vx = V::mul(vx, ib); vy = V::mul(vy, ib); vz = V::mul(vz, ib);
      F qa = SQ(sa), qb = SQ(sb);
      F wa = V::sel(ma, V::mul(V::sub(one, SQ(V::mul(da2, iR))), V::div(qa, V::add(qa, c144))), zero);
      F wb = V::sel(mb, V::mul(V::sub(one, SQ(V::mul(db2, iR))), V::div(qb, V::add(qb, c144))), zero);
      F s2 = SQ(V::add(V::mul(tenth, V::add(da, db)), half));
      F wk = V::mul(V::mul(V::add(wa, wb), T4), V::div(s2, V::add(s2, DF(da, db))));
      F kx = B_(3), ky = B_(4), kz = B_(5), lx = B_(9), ly = B_(10), lz = B_(11);
      F xa = DOT(V::sub(V::mul(tiy, kz), V::mul(tiz, ky)), V::sub(V::mul(tiz, kx), V::mul(tix, kz)), V::sub(V::mul(tix, ky), V::mul(tiy, kx)), ux, uy, uz);
      F xb = DOT(V::sub(V::mul(tjy, lz), V::mul(tjz, ly)), V::sub(V::mul(tjz, lx), V::mul(tjx, lz)), V::sub(V::mul(tjx, ly), V::mul(tjy, lx)), vx, vy, vz);
      F xx = V::mul(xa, xb), xm = DF(xa, xb), xp = SQ(V::add(xa, xb));
      F base = V::add(T, V::add(V::add(DF(DOT(tix, tiy, tiz, ux, uy, uz), DOT(tjx, tjy, tjz, vx, vy, vz)), DF(DOT(kx, ky, kz, ux, uy, uz), DOT(lx, ly, lz, vx, vy, vz))),
                                DF(DOT(tix, tiy, tiz, kx, ky, kz), DOT(tjx, tjy, tjz, lx, ly, lz))));
      F la = DOT(ux, uy, uz, bix, biy, biz), lb = DOT(vx, vy, vz, bjx, bjy, bjz);
      F b = V::add(base, V::mul(f0, DF(DOT(ux, uy, uz, nix, niy, niz), DOT(vx, vy, vz, njx, njy, njz))));
      F n0 = V::add(xx, V::mul(f0, V::mul(la, lb))), d0 = V::mul(V::add(V::add(b, xm), V::mul(f0, DF(la, lb))), V::add(V::add(b, xp), V::mul(f0, SQ(V::add(la, lb)))));
      F f1 = V::mul(B_(24), B_(25));
      la = DOT(ux, uy, uz, B_(15), B_(16), B_(17)); lb = DOT(vx, vy, vz, B_(21), B_(22), B_(23));
      b = V::add(base, V::mul(f1, DF(DOT(ux, uy, uz, B_(12), B_(13), B_(14)), DOT(vx, vy, vz, B_(18), B_(19), B_(20)))));
      F n1 = V::add(xx, V::mul(f1, V::mul(la, lb))), d1 = V::mul(V::add(V::add(b, xm), V::mul(f1, DF(la, lb))), V::add(V::add(b, xp), V::mul(f1, SQ(V::add(la, lb)))));
      F v = V::div(V::mul(wk, V::add(V::mul(n0, d1), V::mul(n1, d0))), V::mul(d0, d1));
      V::store(acc + o, V::add(V::load(acc + o), v));
    }
  }
#undef COL
#undef A_
#undef B_
#undef DOT
#undef SQ
#undef DF
}

// All positive matches of m probes (9 columns, stride pc) against the blocks. Stops before row `stop` if the output is full.
S3_FN int S3_K(cells)(const float* c, int cap, const i32* idx, const float* bx, int nb, int bcap, const float* pr, int pc, int m, int start, float inv, float shift, float r2, int L, int cmax, i32* oj, float* ov, i32* rowst, int room) {
  typedef S3_V V; typedef V::F F;
  const F I = V::set(inv), S = V::set(shift), one = V::set(1.f), half = V::set(0.5f), zero = V::set(0.f), R2 = V::set(r2);
  const float *X = c, *Y = c + cap, *Z = c + 2 * cap, *TX = c + 3 * cap, *TY = c + 4 * cap, *TZ = c + 5 * cap, *CX = c + 6 * cap, *CY = c + 7 * cap, *CZ = c + 8 * cap;
  int k = rowst[start];
  for (int p = start; p < m; ++p) {
    if (k + L + 16 > room) return p;
    const int k0 = k;
    const F px = V::set(pr[p]), py = V::set(pr[pc + p]), pz = V::set(pr[2 * pc + p]);
    const F tx = V::set(pr[3 * pc + p]), ty = V::set(pr[4 * pc + p]), tz = V::set(pr[5 * pc + p]), cx = V::set(pr[6 * pc + p]), cy = V::set(pr[7 * pc + p]), cz = V::set(pr[8 * pc + p]);
    for (int b0 = 0; b0 < nb; b0 += V::W) {
      F ex = V::max(V::sub(V::abs(V::sub(px, V::load(bx + b0))), V::load(bx + 3 * bcap + b0)), zero);
      F ey = V::max(V::sub(V::abs(V::sub(py, V::load(bx + bcap + b0))), V::load(bx + 4 * bcap + b0)), zero);
      F ez = V::max(V::sub(V::abs(V::sub(pz, V::load(bx + 2 * bcap + b0))), V::load(bx + 5 * bcap + b0)), zero);
      u32 bm = V::bits(V::gt(R2, V::add(V::add(V::mul(ex, ex), V::mul(ey, ey)), V::mul(ez, ez))));
      for (; bm; bm &= bm - 1) for (int i = (b0 + __builtin_ctz(bm)) * 16, e = i + 16; i < e; i += V::W) {
        F dx = V::sub(px, V::load(X + i)), dy = V::sub(py, V::load(Y + i)), dz = V::sub(pz, V::load(Z + i));
        F u = V::max(V::sub(one, V::mul(V::add(V::add(V::mul(dx, dx), V::mul(dy, dy)), V::mul(dz, dz)), I)), zero);
        F o = V::add(half, V::mul(half, V::add(V::add(V::mul(tx, V::load(TX + i)), V::mul(ty, V::load(TY + i))), V::mul(tz, V::load(TZ + i)))));
        F h = V::add(half, V::mul(half, V::add(V::add(V::mul(cx, V::load(CX + i)), V::mul(cy, V::load(CY + i))), V::mul(cz, V::load(CZ + i)))));
        F v = V::sub(V::mul(V::mul(V::mul(u, u), V::mul(o, o)), h), S);
        k += V::emit(oj + k, ov + k, idx + i, v, V::bits(V::gt(v, zero)));
      }
    }
    if (k - k0 > cmax) k = k0 + cmax;
    rowst[p + 1] = k;
  }
  return m;
}
