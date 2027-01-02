"""Structure search: geometry contracts, database integrity, file formats and the command line."""
import ctypes
import gzip
import io
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pytest

from parallax import struct3d as s3
from parallax.tables import AA_ALPHABET

try:
    s3.library()
except RuntimeError:
    pytest.skip("structure library not built", allow_module_level=True)

THREE = dict(zip("ACDEFGHIKLMNPQRSTVWY", "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split()))


def backbone(torsions):
    """N, CA, C atoms from phi and psi in degrees."""
    def place(a, b, c, r, theta, phi):
        theta, phi = np.radians(theta), np.radians(phi)
        u = (c - b) / np.linalg.norm(c - b)
        n = np.cross(b - a, u)
        n /= np.linalg.norm(n)
        return c + r * (-np.cos(theta) * u + np.sin(theta) * (np.cos(phi) * np.cross(n, u) + np.sin(phi) * n))
    x = [np.zeros(3), np.array([1.458, 0, 0]), np.array([2.0, 1.42, 0])]
    for i in range(1, len(torsions)):
        x.append(place(*x[-3:], 1.329, 116.2, torsions[i - 1][1]))
        x.append(place(*x[-3:], 1.458, 121.7, 180))
        x.append(place(*x[-3:], 1.525, 111.0, torsions[i][0]))
    return np.array(x).reshape(-1, 3, 3)


def fold(seed, length=120):
    """A protein-like chain: helices and strands joined by loops, kept compact by trying several loops."""
    rng = np.random.default_rng(seed)
    tors = []
    while len(tors) < length:
        ss = (-62, -42, 14) if rng.random() < 0.5 else (-118, 130, 7)
        block = [(ss[0], ss[1])] * (ss[2] + int(rng.integers(-2, 3)))
        loops = [[tuple(rng.uniform((-150, -60), (-55, 160))) for _ in range(4)] for _ in range(6)]
        size = [np.linalg.norm((x := backbone(np.array(tors + lp + block)))[:, 1] - x[:, 1].mean(0), axis=1).max() for lp in loops]
        tors += loops[int(np.argmin(size))] + block
    tors = np.array(tors[:length]) + rng.normal(0, 4, (length, 2))
    return backbone(tors), rng.integers(0, 20, length).astype(np.uint8)


def chains(items, names=None):
    xyz, aa = zip(*items)
    off = np.r_[0, np.cumsum([len(a) for a in aa])].astype(np.int64)
    brk = np.zeros(off[-1], np.uint8)
    brk[off[:-1][np.diff(off) > 0]] = 1
    return s3.Chains(np.concatenate(xyz), np.concatenate(aa), brk, off, names or [f"c{i}" for i in range(len(aa))])


def rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


@pytest.fixture(scope="module")
def items():
    base = [fold(s, 90 + 9 * (s % 7)) for s in range(18)]
    rng = np.random.default_rng(0)
    near = []
    for x, a in base[:9]:                                       # distorted relatives with a new sequence
        b = a.copy()
        b[rng.random(len(b)) < 0.7] = 4
        near.append((x + np.repeat(rng.normal(0, 0.6, (len(x), 1, 3)), 3, 1), b))
    return base + near


@pytest.fixture(scope="module")
def db(items, tmp_path_factory):
    with s3.StructureIndex.build(tmp_path_factory.mktemp("s") / "a.pxdb", chains(items), threads=4) as ix:
        yield ix


def table(h):
    return h.query, h.target, h.values[:, :8], h.ranges, h.pairs


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(table(a), table(b)))


def test_relatives_are_found(items, db):
    h = db.search(chains(items), 50, 10.0)
    best = {q: [t for a, t in zip(h.query, h.target) if a == q][:2] for q in range(len(items))}
    for q in range(len(items)):
        assert best[q][0] == q
        if q < 9:
            assert q + 18 in best[q]
    self_hit = h.query == h.target
    assert np.allclose(h.values[self_hit, 4:6], 1, atol=1e-3) and (h.values[self_hit, 6] < 1e-2).all() and (h.values[self_hit, 7] > 0.999).all()


def test_results_do_not_depend_on_batch_threads_or_reopening(items, db):
    c = chains(items)
    whole = db.search(c, 50, 10.0)
    assert same(whole, db.search(c, 50, 10.0, threads=1))
    for q in (0, 7, 20):
        one = db.search(c.subset([q]), 50, 10.0)
        m = whole.query == q
        assert np.array_equal(one.target, whole.target[m]) and np.array_equal(one.values, whole.values[m])
    with s3.StructureIndex.open(db.path) as again:
        assert same(whole, again.search(c, 50, 10.0))


def test_rigid_motion_changes_nothing(items, db):
    c = chains(items)
    moved = c._replace(xyz=c.xyz @ rotation(1).T + np.array([1e5, -1e5, 1e5]))
    a, b = db.search(c, 50, 10.0), db.search(moved, 50, 10.0)
    assert np.array_equal(a.target, b.target) and np.array_equal(a.ranges, b.ranges) and np.array_equal(a.values[:, :4], b.values[:, :4])


def test_database_order_changes_nothing(items, db, tmp_path):
    c = chains(items)
    p = np.random.default_rng(3).permutation(len(items))
    with s3.StructureIndex.build(tmp_path / "p.pxdb", c.subset(p)) as other:
        a, b = db.search(c, 50, 10.0), other.search(c, 50, 10.0)
    assert np.array_equal(a.target, p[b.target]) and np.array_equal(a.values, b.values)


def test_pairs_are_symmetric(items):
    c = chains(items)
    n = len(items)
    pr = np.stack(np.triu_indices(n), 1)
    a, fa = s3.pair_evidence(c, c, pr)
    b, fb = s3.pair_evidence(c, c, pr[:, ::-1])
    assert np.array_equal(a, b) and np.array_equal(fa, fb[:, ::-1])


def test_instruction_sets_agree(items, tmp_path):
    """Run in fresh processes, since the level can only be lowered."""
    import subprocess
    import sys
    np.savez(tmp_path / "c.npz", **{k: v for k, v in chains(items)._asdict().items() if k != "names"})
    code = ("import sys, numpy as np\nfrom parallax import struct3d as s\nz = np.load(sys.argv[1]); c = s.Chains(z['xyz'], z['aa'], z['brk'], z['off'], [])\n"
            "s.library().s3_isa(int(sys.argv[2]))\nh = s.StructureIndex.build(sys.argv[3], c).search(c, 50, 1e9)\nnp.savez(sys.argv[3] + '.npz', t=h.target, v=h.values, p=h.pairs)")
    out = []
    for level in (0, 1, 2):
        f = str(tmp_path / f"{level}.pxdb")
        subprocess.run([sys.executable, "-c", code, str(tmp_path / "c.npz"), str(level), f], check=True)
        out.append((np.load(f + ".npz"), open(f, "rb").read()))
    for z, raw in out[1:]:
        assert raw == out[0][1] and all(np.array_equal(z[k], out[0][0][k]) for k in "tvp")


def test_looser_evalue_only_adds_hits(items, db):
    c = chains(items)
    full = db.search(c, 50, 1000.0)
    for e in (10.0, 1e-2):
        part = db.search(c, 50, e)
        for q in range(len(items)):
            a, b = full.values[full.query == q], part.values[part.query == q]
            assert np.array_equal(a[a[:, 1] <= e], b)
    top = db.search(c, 2, 1000.0)
    for q in range(len(items)):
        assert np.array_equal(full.values[full.query == q][:2], top.values[top.query == q])
    plain = db.search(c, 50, 1000.0, superpose=False)
    assert np.array_equal(plain.values[:, :4], full.values[:, :4]) and np.array_equal(plain.ranges, full.ranges) and not plain.values[:, 4:].any()
    ranged = db.search(c, 50, 1000.0, alignments=False, superpose=False)
    assert np.array_equal(ranged.values[:, :4], full.values[:, :4]) and np.array_equal(ranged.ranges, full.ranges)
    assert not len(ranged.pairs)
    bare = db.search(c, 50, 1000.0, scores_only=True)
    assert np.array_equal(bare.values[:, :4], full.values[:, :4]) and np.array_equal(bare.ranges[:, :2], full.ranges[:, :2])
    assert not bare.ranges[:, 2:].any() and not len(bare.pairs)


def conformers(shift, seed=0):
    """Thirty folds, each with a second conformer of the same sequence, and a relative of every second conformer."""
    rng = np.random.default_rng(seed)
    base = [fold(s, 90 + 3 * (s % 9)) for s in range(30)]

    def bend(x, size):                                          # a smooth change of shape, then coordinate error
        knots = np.linspace(0, len(x) - 1, 8)
        move = np.stack([np.interp(np.arange(len(x)), knots, k) for k in rng.normal(0, size, (3, 8))], 1)
        return x + move[:, None] + rng.normal(0, 0.05, (len(x), 1, 3))

    second = [(bend(x, shift), a) for x, a in base]
    queries = [(bend(x, 0.3), rng.integers(0, 20, len(a)).astype(np.uint8)) for x, a in second]
    return base + second, queries


@pytest.mark.parametrize("shift", [0.3, 0.8, 1.6])
def test_cutoffs_only_shorten_the_list_when_entries_share_a_sequence(tmp_path, shift):
    """A conformer may match better than the one that represents its sequence, and must survive every cutoff."""
    entries, queries = conformers(shift)
    with s3.StructureIndex.build(tmp_path / "c.pxdb", chains(entries)) as ix:
        assert ix.groups == 30 and ix.n == 60
        full = ix.search(chains(queries), 60, 1e9)
        rows = [full.query == q for q in range(30)]
        for e in (1e3, 10.0, 0.1, 1e-3, 1e-5):
            part = ix.search(chains(queries), 60, e)
            for q, r in enumerate(rows):
                keep = full.values[r][:, 1] <= e
                assert np.array_equal(full.target[r][keep], part.target[part.query == q])
                assert np.array_equal(full.values[r][keep], part.values[part.query == q])
        for k in (1, 2, 3, 7):
            part = ix.search(chains(queries), k, 1e9)
            for q, r in enumerate(rows):
                assert np.array_equal(full.target[r][:k], part.target[part.query == q])
                assert np.array_equal(full.values[r][:k], part.values[part.query == q])


def test_hidden_entry_has_no_say_through_its_group(tmp_path):
    """When the representative of a sequence is hidden, the query is aligned with another member, not with it."""
    entries, _ = conformers(1.6)
    c = chains(entries)
    with s3.StructureIndex.build(tmp_path / "c.pxdb", c) as ix:
        h = ix.search(c, 60, 1e9, hide=np.arange(60))
        other = (np.arange(60) + 30) % 60
        assert not (h.query == h.target).any()
        pair = s3.pair_evidence(c, c, np.stack([np.arange(60), other], 1), s3.load_basis())[0][:, 4]
        for q in range(60):
            hit = (h.query == q) & (h.target == other[q])
            assert hit.sum() == 1 and h.values[hit, 3][0] == pytest.approx(pair[q], abs=1e-5)


def test_struct3d_compiles_with_macos_math_macros(tmp_path):
    """Apple <math.h> defines DOMAIN, SING, OVERFLOW, UNDERFLOW, TLOSS and PLOSS as integer macros."""
    import sys
    compilers = [c for name in ("clang++", "g++") if (c := shutil.which(name))]
    if not compilers and (c := shutil.which("c++")):
        compilers = [c]
    src = Path(s3.__file__).parent / "csrc" / "parallax_struct3d.cpp"
    if not compilers or not src.is_file():
        pytest.skip("needs a C++ compiler and the library sources")
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    threads = [] if sys.platform == "darwin" else ["-pthread"]
    macros = ["-DDOMAIN=1", "-DSING=2", "-DOVERFLOW=3", "-DUNDERFLOW=4", "-DTLOSS=5", "-DPLOSS=6"]
    for idx, compiler in enumerate(compilers):
        out = tmp_path / f"libparallax_struct3d_macos_{idx}{ext}"
        subprocess.run(
            [compiler, "-O3", "-std=c++17", "-fPIC", "-shared", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", *threads, *macros, str(src), "-o", str(out)],
            check=True,
        )
        assert ctypes.CDLL(str(out)).s3_abi() == s3._ABI


def test_banded_alignment_ignores_everything_outside_the_band(tmp_path):
    """Scores left over from earlier rows must not enter the band, whether it stays, steps or jumps."""
    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    header = Path(s3.__file__).parent / "csrc" / "structure_align.hpp"
    if compiler is None or not header.is_file():
        pytest.skip("needs a C++ compiler and the library sources")
    src = tmp_path / "band.cpp"
    src.write_text('#include "structure_align.hpp"\n'
                   'extern "C" float band(const float* S, int m, int n, const int* lo, int w, float go, float ge, int* a, int* b, int* k) {\n'
                   "  s3::Work W; std::vector<s3::i32> x, y; float best; s3::sw(S, m, n, lo, w, go, ge, W, x, y, best);\n"
                   "  *k = (int)x.size(); for (int i = 0; i < *k; ++i) { a[i] = x[i]; b[i] = y[i]; } return best; }\n")
    subprocess.run([compiler, "-O1", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC", "-pthread", f"-I{header.parent}", str(src), "-o", str(tmp_path / "band.so")], check=True)
    fn = ctypes.CDLL(str(tmp_path / "band.so")).band
    fn.restype = ctypes.c_float

    def run(table, n, lo, w):
        table = np.ascontiguousarray(table, np.float32)
        m = len(table)
        a, b, k = np.zeros(m + n, np.int32), np.zeros(m + n, np.int32), ctypes.c_int()
        lo = None if lo is None else np.ascontiguousarray(lo, np.int32)
        best = fn(table.ctypes.data_as(ctypes.c_void_p), m, n, None if lo is None else lo.ctypes.data_as(ctypes.c_void_p), w,
                  ctypes.c_float(2), ctypes.c_float(0.5), a.ctypes.data_as(ctypes.c_void_p), b.ctypes.data_as(ctypes.c_void_p), ctypes.byref(k))
        return best, list(zip(a[:k.value], b[:k.value]))

    def plain(full, lo, w, go=2.0, ge=0.5):
        """The recurrence written out in full, where a cell outside the band holds no score and no gap."""
        m, n = full.shape
        h, e, f = np.zeros((m + 1, n + 1)), np.full((m + 1, n + 1), -np.inf), np.full((m + 1, n + 1), -np.inf)
        for i in range(m):
            for j in range(lo[i], min(n, lo[i] + w)):
                e[i + 1, j + 1] = max(e[i + 1, j] - ge, h[i + 1, j] - go)
                f[i + 1, j + 1] = max(f[i, j + 1] - ge, h[i, j + 1] - go)
                h[i + 1, j + 1] = max(0, h[i, j] + full[i, j], e[i + 1, j + 1], f[i + 1, j + 1])
        return h.max()

    def compare(full, lo, w):
        m, n = full.shape
        band = np.zeros((m, w), np.float32)
        for i, a in enumerate(lo):
            band[i, :min(w, n - a)] = full[i, a:a + w]
        got = run(band, n, lo, w)
        assert got[0] == plain(full, lo, w)
        assert all(lo[i] <= j < lo[i] + w for i, j in got[1])
        return got

    full = np.zeros((5, 5), np.float32)
    full[0, 0], full[4, 1] = 10, 3
    assert compare(full, [0, 1, 1, 1, 1], 2) == (10.0, [(0, 0)])
    rng = np.random.default_rng(0)
    for _ in range(400):
        m, n, w = (int(v) for v in rng.integers((4, 4, 2), (14, 18, 6)))
        lo = np.minimum(np.cumsum(rng.choice([0, 0, 1, 2, w + 1], m)), n - 1)
        full = np.round(rng.normal(-0.5, 3, (m, n)) * 4) / 4    # exact in binary, so sums compare exactly
        best, path = compare(full.astype(np.float32), lo, w)
        assert run(full, n, None, n)[0] == plain(full, np.zeros(m, int), n)
        if path:                                                # the path accounts for the whole score
            total = sum(full[i, j] for i, j in path)
            gaps = [(c - a - 1, d - b - 1) for (a, b), (c, d) in zip(path, path[1:])]
            assert best == total - sum(2 + 0.5 * (g - 1) for pair in gaps for g in pair if g)


def test_reading_direction_and_hand_must_agree(items, db, tmp_path):
    """Reversed or mirrored atoms do not match natural proteins, but match chains read the same way."""
    back = chains([(x[::-1, ::-1].copy(), a[::-1].copy()) for x, a in items])
    mirror = chains([(x * np.array([-1, 1, 1]), a) for x, a in items])
    for bad in (back, mirror):
        assert len(db.search(bad, 50, 1.0).query) == 0
        with s3.StructureIndex.build(tmp_path / "bad.pxdb", bad) as ix:
            h = ix.search(bad, 50, 1.0)
        first = np.searchsorted(h.query, np.arange(len(items)))
        assert np.array_equal(h.target[first], np.arange(len(items)))
        assert any((h.query == q).any() and (h.target[h.query == q] == q + 18).any() for q in range(9))
    trace = chains(items)
    trace = trace._replace(xyz=trace.xyz[:, 1])
    h = db.search(trace, 50, 1.0)                              # a C-alpha trace still works
    assert set(h.query[h.query == h.target]) == set(range(len(items)))


def test_both_domains_of_a_chain_keep_their_relatives(tmp_path):
    """Relatives of one domain must not end the search for those of the other (at E <= 1.0)."""
    rng = np.random.default_rng(0)
    base = [fold(s, 110) for s in range(60)]

    def relative(f):
        return base[f][0] + rng.normal(0, 1.3, (110, 1, 3)), rng.integers(0, 20, 110).astype(np.uint8)

    family = np.repeat(np.arange(60), [150, 150] + [5] * 58)
    entries = [relative(f) for f in family]
    a, b = relative(0), relative(1)
    both = (np.concatenate([a[0], b[0] + np.array([70.0, 0, 0])]), np.concatenate([a[1], b[1]]))
    with s3.StructureIndex.build(tmp_path / "two.pxdb", chains(entries)) as ix:
        h = ix.search(chains([both, a, b]), 5000, 1.0, alignments=False, superpose=False)
    found = np.array([[(family[h.target[h.query == q]] == f).sum() for f in (0, 1)] for q in range(3)])
    assert found[1, 0] > 10 and found[2, 1] > 10
    assert found[0, 0] >= found[1, 0] / 4 and found[0, 1] >= found[2, 1] / 4


def test_large_families_report_only_measured_pair_alignments(tmp_path):
    """Every reported hit in a large family carries its true measured pair score — never an unaligned inferred score."""
    rng = np.random.default_rng(2)
    base = [fold(s, 100) for s in range(12)]

    def relative(f):
        return base[f][0] + rng.normal(0, 0.8, (100, 1, 3)), rng.integers(0, 20, 100).astype(np.uint8)

    family = np.repeat(np.arange(12), [80] + [3] * 11)
    entries = [relative(f) for f in family]
    db_c = chains(entries)
    qa, aa = relative(0)
    qb, ab = relative(1)
    chim = (np.concatenate([qa[:45], qb[55:] + (qa[44, 1] - qb[55, 1] + np.array([3.8, 0.0, 0.0]))]), np.concatenate([aa[:45], ab[55:]]))
    q_c = chains([relative(0), chim])
    with s3.StructureIndex.build(tmp_path / "f.pxdb", db_c) as ix:
        h = ix.search(q_c, 200, 10.0)
        h0_mask = h.query == 0
        assert (family[h.target[h0_mask]] == 0).sum() >= 75 and not family[h.target[h0_mask][:75]].any()
        assert (h.ranges[h0_mask, 7] > 50).all() and (h.values[h0_mask, 5] > 0.5).all()
        pairs_arr = np.column_stack([h.query, h.target]).astype(np.int32)
        ev, _ = s3.pair_evidence(q_c, db_c, pairs_arr)
        np.testing.assert_allclose(h.values[:, 3], ev[:, -1], atol=1e-4)
        bare = ix.search(q_c, 200, 10.0, scores_only=True)
        assert np.array_equal(bare.target, h.target) and np.array_equal(bare.values[:, :4], h.values[:, :4])


def test_rot_fast_near_minus_identity_matches_jacobi(tmp_path):
    """Triple-degenerate Horn matrices around -I must not pick the -3 minimum eigenvector."""
    import sys
    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    header = Path(s3.__file__).parent / "csrc" / "structure_common.hpp"
    if compiler is None or not header.is_file():
        pytest.skip("needs a C++ compiler and the library sources")
    src = tmp_path / "rot_chk.cpp"
    src.write_text(
        '#include "structure_common.hpp"\n'
        'extern "C" int check_rot_minus_i(double* out_err) {\n'
        '  const double M0[9] = {-1.0000000000004432, -1.6614452968582093e-13, -3.0373937266338624e-13,\n'
        '                        -3.0091646789100502e-13, -1.0000000000006282, -6.3735689930690307e-13,\n'
        '                         7.3454353333529369e-13, -6.0833803056011954e-13, -1.0000000000002962};\n'
        '  float R0[9], R1[9];\n'
        '  s3::rot_from_cov(M0, R0); s3::rot_fast(M0, R1);\n'
        '  double tr0 = 0, tr1 = 0;\n'
        '  for (int i = 0; i < 9; ++i) { tr0 += (double)R0[i] * M0[i]; tr1 += (double)R1[i] * M0[i]; }\n'
        '  *out_err = tr0 - tr1;\n'
        '  return (tr0 - tr1 <= 1e-4) ? 0 : 1;\n'
        '}\n'
    )
    threads = [] if sys.platform == "darwin" else ["-pthread"]
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    subprocess.run([compiler, "-O3", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC", *threads, f"-I{header.parent}", str(src), "-o", str(tmp_path / f"rot_chk{ext}")], check=True)
    lib = ctypes.CDLL(str(tmp_path / f"rot_chk{ext}"))
    err = ctypes.c_double(999.0)
    rc = lib.check_rot_minus_i(ctypes.byref(err))
    assert rc == 0 and abs(err.value) <= 1e-4, f"rot_fast near -I failed with trace loss {err.value}"


def test_long_chain_contact_buffer_stays_bounded(tmp_path):
    """contact_excess streams block pairs in bounded memory rather than reserving O(K^2 / 16) entries."""
    import sys
    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    header = Path(s3.__file__).parent / "csrc" / "structure_align.hpp"
    if compiler is None or not header.is_file():
        pytest.skip("needs a C++ compiler and the library sources")
    src = tmp_path / "contact_mem.cpp"
    src.write_text(
        '#include "structure_align.hpp"\n'
        'extern "C" long long check_contact_cap(int L, double* score_out) {\n'
        '  std::vector<float> X((size_t)L * 9);\n'
        '  std::vector<s3::u8> aa(L, 0), brk(L, 0); brk[0] = 1;\n'
        '  for (int i = 0; i < L; ++i) {\n'
        '    float cx = 1.5f * i, cy = 5.0f * std::sin(0.6f * i), cz = 5.0f * std::cos(0.6f * i);\n'
        '    X[9 * i + 0] = cx - 1.2f; X[9 * i + 1] = cy; X[9 * i + 2] = cz;\n'
        '    X[9 * i + 3] = cx;        X[9 * i + 4] = cy; X[9 * i + 5] = cz;\n'
        '    X[9 * i + 6] = cx + 1.2f; X[9 * i + 7] = cy; X[9 * i + 8] = cz;\n'
        '  }\n'
        '  s3::Chain A; s3::ingest(A, {X.data(), false, 9, 3}, 0, aa.data(), brk.data(), L); s3::derive(A);\n'
        '  s3::Aln al; al.a.resize(L); al.b.resize(L);\n'
        '  for (int i = 0; i < L; ++i) al.a[i] = al.b[i] = i;\n'
        '  s3::Work W;\n'
        '  *score_out = s3::contact_excess(A, A, al, W, 0.25f);\n'
        '  return (long long)W.ii_.capacity();\n'
        '}\n'
    )
    threads = [] if sys.platform == "darwin" else ["-pthread"]
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    subprocess.run([compiler, "-O3", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC", *threads, f"-I{header.parent}", str(src), "-o", str(tmp_path / f"cmem{ext}")], check=True)
    lib = ctypes.CDLL(str(tmp_path / f"cmem{ext}"))
    lib.check_contact_cap.restype = ctypes.c_longlong
    sc = ctypes.c_double(0.0)
    cap = lib.check_contact_cap(ctypes.c_int(12000), ctypes.byref(sc))
    assert sc.value > 0.0 and cap <= 65536, f"unbounded contact buffer capacity={cap} (expected <= 65536)"


def test_multidomain_paralogs_do_not_blind_smaller_domains_and_bad_start_falls_back(tmp_path):
    """Full-length 3-domain paralogs in the DB must not suppress secondary domain scans, and bad start poses fall back."""
    import sys
    rng = np.random.default_rng(17)
    d0 = fold(10, 65)
    d1 = fold(11, 95)
    d2 = fold(12, 220)
    others = [fold(20 + k, 110) for k in range(15)]

    def rel(dom, noise=0.55):
        x, a = dom
        return x @ rotation(int(rng.integers(1, 10000))).T + rng.normal(0, noise, x.shape), rng.integers(0, 20, len(a)).astype(np.uint8)

    def make_paralog():
        p0, a0 = rel(d0, 0.35)
        p1, a1 = rel(d1, 0.35)
        p2, a2 = rel(d2, 0.35)
        return (
            np.concatenate([p0, p1 + np.array([65.0, 0.0, 0.0]), p2 + np.array([150.0, 0.0, 0.0])]),
            np.concatenate([a0, a1, a2]),
        )

    entries = []
    tags = []
    for _ in range(80):
        entries.append(rel(d2)); tags.append(2)
    for _ in range(18):
        entries.append(rel(d0)); tags.append(0)
    for _ in range(18):
        entries.append(rel(d1)); tags.append(1)
    for bg in others:
        for _ in range(3):
            entries.append(rel(bg)); tags.append(-1)
    par_start = len(entries)
    for _ in range(4):
        entries.append(make_paralog()); tags.append(99)
    tags = np.array(tags)

    db_c = chains(entries)
    with s3.StructureIndex.build(tmp_path / "kin_par.pxdb", db_c) as ix:
        q_par = db_c.subset([par_start, par_start + 1])
        h = ix.search(q_par, 500, 10.0, hide=np.array([par_start, par_start + 1], np.int32), scores_only=True)
        for qi in range(2):
            hit_tags = tags[h.target[h.query == qi]]
            assert (hit_tags == 0).sum() >= 10, f"paralog {qi} lost domain 0 (SH3) hits: {(hit_tags == 0).sum()}"
            assert (hit_tags == 1).sum() >= 10, f"paralog {qi} lost domain 1 (SH2) hits: {(hit_tags == 1).sum()}"
            assert (hit_tags == 2).sum() >= 40, f"paralog {qi} lost domain 2 (Kinase) hits: {(hit_tags == 2).sum()}"

    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    header = Path(s3.__file__).parent / "csrc" / "structure_align.hpp"
    if compiler is not None and header.is_file():
        src = tmp_path / "bad_start.cpp"
        src.write_text(
            '#include "structure_align.hpp"\n'
            'extern "C" int check_bad_start() {\n'
            '  const int L = 90;\n'
            '  std::vector<float> X((size_t)L * 9);\n'
            '  std::vector<s3::u8> aa(L), brk(L, 0); brk[0] = 1;\n'
            '  for (int i = 0; i < L; ++i) {\n'
            '    aa[i] = (s3::u8)((i * 7) % 20);\n'
            '    float cx = 1.6f * i, cy = 6.0f * std::sin(0.5f * i), cz = 6.0f * std::cos(0.7f * i);\n'
            '    X[9 * i + 0] = cx - 1.2f; X[9 * i + 1] = cy; X[9 * i + 2] = cz;\n'
            '    X[9 * i + 3] = cx;        X[9 * i + 4] = cy; X[9 * i + 5] = cz;\n'
            '    X[9 * i + 6] = cx + 1.2f; X[9 * i + 7] = cy; X[9 * i + 8] = cz;\n'
            '  }\n'
            '  s3::Chain A; s3::ingest(A, {X.data(), false, 9, 3}, 0, aa.data(), brk.data(), L); s3::derive(A);\n'
            '  s3::Whitener w1{}; for (int d = 0; d < s3::ND; ++d) w1.W[d * s3::ND + d] = 1.f;\n'
            '  std::vector<float> F((size_t)L * s3::NF); s3::raw_desc(A, F.data()); s3::encode(w1, F.data(), A);\n'
            '  s3::Work W; s3::AParams p; float o0[s3::NCH], o1[s3::NCH];\n'
            '  s3::Aln a0 = s3::align_pair(A, A, p, W, o0, nullptr, nullptr);\n'
            '  s3::Pose bad; bad.R[0] = -1; bad.R[4] = -1; bad.R[8] = 1; bad.t = {500.f, -500.f, 300.f};\n'
            '  s3::Aln a1 = s3::align_pair(A, A, p, W, o1, nullptr, &bad);\n'
            '  return ((int)a1.a.size() >= 80 && a1.score >= 0.9f * a0.score) ? 0 : 1;\n'
            '}\n'
        )
        threads = [] if sys.platform == "darwin" else ["-pthread"]
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        subprocess.run([compiler, "-O2", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC", *threads, f"-I{header.parent}", str(src), "-o", str(tmp_path / f"bstart{ext}")], check=True)
        assert ctypes.CDLL(str(tmp_path / f"bstart{ext}")).check_bad_start() == 0


def test_degenerate_chains(items, tmp_path):
    rng = np.random.default_rng(1)
    bad = [(x[:k], a[:k]) for k in range(1, 7) for x, a in [items[0]]]
    bad.append((np.zeros((60, 3, 3)), np.zeros(60, np.uint8)))
    hole = items[1][0].copy()
    hole[20:25, 1] = np.nan
    hole[40, 0] = np.nan
    bad += [(hole, items[1][1]), (np.full((30, 3, 3), np.nan), np.zeros(30, np.uint8)), (rng.normal(0, 1e8, (50, 3, 3)), np.full(50, 20, np.uint8)), (np.zeros((0, 3, 3)), np.zeros(0, np.uint8))]
    c = chains(list(items) + bad)
    with s3.StructureIndex.build(tmp_path / "d.pxdb", c) as ix:
        h = ix.search(c, 100, 10.0)
    assert np.isfinite(h.values).all() and (h.ranges[:, 6] <= h.ranges[:, 7]).all()
    k = len(items) + 7
    assert 1 in h.target[h.query == k]                          # the chain with a hole still finds its source


def test_empty_database_and_queries(items, tmp_path):
    none = s3.Chains(np.zeros((0, 3, 3)), np.zeros(0, np.uint8), np.zeros(0, np.uint8), np.zeros(1, np.int64), [])
    with s3.StructureIndex.build(tmp_path / "e.pxdb", none) as ix:
        assert len(ix.search(chains(items), 5, 10.0).query) == 0
    with s3.StructureIndex.build(tmp_path / "one.pxdb", chains(items[:1])) as ix:
        assert len(ix.search(none, 5, 10.0).query) == 0 and ix.search(chains(items[:1]), 5, 10.0).target.tolist() == [0]


def test_damaged_database_is_refused(items, db, tmp_path):
    raw = open(db.path, "rb").read()
    rng = np.random.default_rng(0)
    c = chains(items[:4])
    for k in range(60):
        b = bytearray(raw)
        if k < 10:
            b = b[:int(rng.integers(0, len(b)))]
        else:
            lo = 0 if k < 20 else (len(b) * 2 // 3 if k < 50 else 64)
            for p in rng.integers(lo, len(b), 8):
                b[p] = int(rng.integers(0, 256))
        f = tmp_path / "x.pxdb"
        f.write_bytes(b)
        try:
            with s3.StructureIndex.open(f) as ix:
                ix.search(c, 20, 10.0)
        except (RuntimeError, UnicodeDecodeError, IndexError):
            pass


def test_hidden_entry_never_appears(items, db):
    n = len(items)
    h = db.search(chains(items), 50, 1e9, hide=np.arange(n))
    assert not (h.query == h.target).any() and len(h.query)


# ---------------------------------------------------------------- files

def pdb_text(x, a, chain="A", title=None):
    out = [f"TITLE     {title}"] if title else []
    k = 1
    for i, (r, c) in enumerate(zip(x, a)):
        for name, p in zip(("N", "CA", "C"), r):
            out.append(f"ATOM  {k:5d}  {name:<3s} {THREE[AA_ALPHABET[c]]} {chain}{i + 1:4d}    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00 20.00           {name[0]}")
            k += 1
    return "\n".join(out + ["TER", "END", ""])


def cif_text(x, a, chain="A"):
    cols = "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_seq_id Cartn_x Cartn_y Cartn_z auth_seq_id auth_asym_id pdbx_PDB_model_num".split()
    out = ["data_test", "loop_"] + ["_atom_site." + c for c in cols]
    k = 1
    for i, (r, c) in enumerate(zip(x, a)):
        for name, p in zip(("N", "CA", "C"), r):
            out.append(f"ATOM {k} {name[0]} {name} . {THREE[AA_ALPHABET[c]]} {chain} {i + 1} {p[0]:.3f} {p[1]:.3f} {p[2]:.3f} {i + 1} {chain} 1")
            k += 1
    return "\n".join(out + ["#", ""])


@pytest.fixture(scope="module")
def folder(items, tmp_path_factory):
    d = tmp_path_factory.mktemp("files")
    (d / "sub").mkdir()
    for i, (x, a) in enumerate(items[:12]):
        if i % 3 == 0:
            (d / f"p{i:02d}.pdb").write_text(pdb_text(x, a, title=f"PROTEIN {i}"))
        elif i % 3 == 1:
            (d / f"p{i:02d}.cif").write_text(cif_text(x, a))
        else:
            (d / "sub" / f"p{i:02d}.pdb.gz").write_bytes(gzip.compress(pdb_text(x, a).encode()))
    return d


def test_formats_give_the_same_chains(items, folder, tmp_path):
    got = s3.read_chains(folder)
    order = {n.split("\t")[0]: k for k, n in enumerate(got.names)}
    for i in range(12):
        k = order[f"p{i:02d}"]
        r = slice(got.off[k], got.off[k + 1])
        assert np.array_equal(got.aa[r], items[i][1])
        d = got.xyz[r] - items[i][0]
        assert np.abs(d - d.mean((0, 1))).max() < 2e-3
    tar = tmp_path / "all.tar.gz"
    with tarfile.open(tar, "w:gz") as tf:
        for f in sorted(folder.rglob("p*")):
            b = f.read_bytes()
            info = tarfile.TarInfo(f.relative_to(folder).as_posix())
            info.size = len(b)
            tf.addfile(info, io.BytesIO(b))
    t = s3.read_chains(tar)
    assert sorted(t.names) == sorted(got.names) and len(t.aa) == len(got.aa)


def test_chain_selection_and_first_model(items, tmp_path):
    f = tmp_path / "two.pdb"
    a, b = pdb_text(*items[0], chain="A"), pdb_text(*items[1], chain="B")
    f.write_text("MODEL        1\n" + a.replace("END\n", "") + b.replace("END\n", "") + "ENDMDL\nMODEL        2\n" + a + "ENDMDL\n")
    assert s3.read_chains(f).names == ["two_A", "two_B"]
    only = s3.read_chains(f"{f}:B")
    assert only.names == ["two_B"] and len(only.aa) == len(items[1][1])


def test_native_reader_matches_the_reference(items, folder, tmp_path, monkeypatch):
    x, a = items[0]
    y, b = items[1]
    one, cif = pdb_text(x, a), cif_text(x, a)
    two = one.replace("END\n", "") + pdb_text(y, b, "B")
    texts = {
        "same.pdb": one, "sub/same.pdb": one, "sub/deep/same.cif": cif, "two.pdb": two, "sub/two.pdb": two,
        "titled.pdb": pdb_text(x, a, title="SOME  TITLE"), "crlf.pdb": one.replace("\n", "\r\n"),
        "quoted.cif": cif.replace("data_test", "data_test\n_struct.title 'A quoted title'").replace(" A ", " 'A' "),
        "block.cif": cif.replace("data_test", "data_test\n_struct.title\n;A title\nover two lines\n;"),
        "models.cif": cif + "\n".join(line[:-1] + "2" for line in cif.splitlines() if line.startswith("ATOM")) + "\n",
        "odd.pdb": "REMARK caf\u00e9\n" + two,                    # left to the reference reader
    }
    for name, text in texts.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(text.encode())
    for source in (folder, tmp_path, tmp_path / "quoted.cif"):
        fast = s3.read_chains(source, workers=4)
        with monkeypatch.context() as m:
            m.setattr(s3, "_native_reader", lambda workers: None)
            slow = s3.read_chains(source)
        assert fast.names == slow.names and len(fast.names)
        for u, v in zip(fast, slow):
            if isinstance(u, np.ndarray):
                assert u.dtype == v.dtype and u.shape == v.shape and u.tobytes() == v.tobytes()


def test_columns_are_consistent(folder):
    cols = ["qseqid", "sseqid", "pident", "length", "mismatch", "gapopen", "qstart", "qend", "sstart", "send", "evalue", "bitscore", "qaln", "taln", "cigar", "tmscore", "lddt", "rmsd", "u", "t"]
    hits = s3.search_structures(folder, folder, outfmt=cols, quiet=True)
    assert {h["qseqid"] for h in hits if h["qseqid"] == h["sseqid"]} == {f"p{i:02d}" for i in range(12)}
    for h in hits:
        q, t = h["qaln"], h["taln"]
        assert len(q) == len(t) == h["length"] and q.count("-") + t.count("-") == h["gaps"]
        assert len(q.replace("-", "")) == h["qend"] - h["qstart"] + 1 and len(t.replace("-", "")) == h["send"] - h["sstart"] + 1
        ident = sum(x == y for x, y in zip(q, t))
        assert abs(h["pident"] - 100 * ident / h["length"]) < 1e-9 and h["pident"] <= 100
        assert h["mismatch"] == sum(x != y for x, y in zip(q, t) if "-" not in (x, y))
        assert 0 <= h["tmscore"] <= 1.0001 and 0 <= h["lddt"] <= 1


def test_written_table_matches_the_returned_hits(folder, tmp_path):
    out, db = tmp_path / "o.tsv", tmp_path / "db.pxdb"
    s3.makedb(folder, db, quiet=True)
    hits = s3.search_structures(folder, db, evalue=1000.0, quiet=True)
    assert any(h["gapopen"] for h in hits)
    every = sorted(s3._TABLE_COLS)
    for cols in (every, ["qseqid", "sseqid", "evalue", "bitscore", "score", "stitle"], ["sseqid", "length", "length", "u"]):
        s3.search_structures(folder, db, out=out, evalue=1000.0, outfmt=cols, quiet=True)
        assert out.read_text() == "".join("\t".join(s3._FORMAT.get(c, "{}").format(h[c]) for c in cols) + "\n" for h in hits)
    s3.search_structures(folder, db, out=out, evalue=0.0, quiet=True)
    assert out.read_text() == ""


def test_superposition_moves_the_query_onto_the_target(items, folder, tmp_path):
    x, a = items[0]
    far = x @ rotation(5).T + np.array([700.0, -300.0, 50.0])
    f = tmp_path / "far.pdb"
    f.write_text(pdb_text(far, a))
    h = next(h for h in s3.search_structures(f, folder, outfmt="6 sseqid u t", quiet=True) if h["sseqid"] == "p00")
    u, t = np.array(h["u"].split(","), float).reshape(3, 3), np.array(h["t"].split(","), float)
    assert np.abs(far @ u.T + t - x).max() < 0.1


def test_command_line(folder, tmp_path, capsys):
    from parallax.cli import main
    out, db = tmp_path / "o.tsv", tmp_path / "db.pxdb"
    main(["makedb", "-i", str(folder), "-d", str(db), "-q"])
    assert s3.is_structure_db(db)
    main(["search", str(folder), str(db), "-o", str(out), "-q"])
    first = out.read_text()
    assert all(len(line.split("\t")) == 12 for line in first.splitlines()) and len(first.splitlines()) >= 12
    main(["blastp", "-q", str(folder), "-d", str(db), "-o", str(out), "--quiet"])
    assert out.read_text() == first
    main(["search", str(folder / "p00.pdb"), str(db), "-o", str(out), "--outfmt", "a3m", "-q"])
    rows = out.read_text().splitlines()
    assert rows[0] == ">p00" and all(sum(ch == "-" or ch.isupper() for ch in s) == len(rows[1]) for s in rows[1::2])
    fasta = tmp_path / "q.fa"
    fasta.write_text(">a\nMKVL\n")
    with pytest.raises(SystemExit):
        main(["search", str(fasta), str(db)])
    assert "structures on both sides" in capsys.readouterr().err
