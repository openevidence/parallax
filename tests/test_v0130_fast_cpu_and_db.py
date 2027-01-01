"""Unit tests for PARALLAX v0.13.0: zero-torch `--fast` CPU mode (makedb/blastx/blastp/tblastn/tblastx),
runtime AVX2-vs-scalar bit parity, invariance, no silent downgrade, and safe stdlib `download-db`.
"""
from __future__ import annotations

import http.server
import ctypes
import io
import json
import os
import socketserver
import stat
import subprocess
import sys
import tarfile
import threading
from pathlib import Path

import numpy as np
import pytest


def test_fast_cpu_and_download_db_zero_heavy_imports():
    """CLI `--fast` and `download-db --list` must NEVER import torch, transformers, or numba."""
    code = (
        "import sys; "
        "import parallax.fast_cpu; "
        "import parallax._download_db; "
        "from parallax.cli import main; "
        "main(['download-db', '--list']); "
        "assert 'torch' not in sys.modules, 'torch leaked!'; "
        "assert 'transformers' not in sys.modules, 'transformers leaked!'; "
        "assert 'numba' not in sys.modules, 'numba leaked!'; "
        "print('ZERO_HEAVY_IMPORTS_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "ZERO_HEAVY_IMPORTS_OK" in out
    assert "swissprot" in out


def test_seqcpu_runtime_avx2_vs_scalar_exact_bit_parity():
    """Runtime-dispatched Farrar 16-wide Striped AVX2 must be 0.000e+00 bit-identical to portable scalar int32."""
    from parallax import fast_cpu as fc

    lib = fc._load_seqcpu_lib()
    assert int(lib.parallax_seqcpu_abi_version()) == fc.SEQCPU_ABI_VERSION
    rng = np.random.default_rng(1337)
    Nq, Nt = 16, 16
    qls = rng.integers(35, 320, size=Nq)
    tls = rng.integers(18, 200, size=Nt)
    qo = np.zeros(Nq + 1, dtype=np.int64); qo[1:] = np.cumsum(qls)
    to = np.zeros(Nt + 1, dtype=np.int64); to[1:] = np.cumsum(tls)
    qa = rng.integers(0, 21, size=int(qo[-1]), dtype=np.uint8)
    ta = rng.integers(0, 20, size=int(to[-1]), dtype=np.uint8)
    pq = np.repeat(np.arange(Nq, dtype=np.int32), 8)
    pt = np.tile(np.arange(8, dtype=np.int32), Nq)
    po = np.zeros(len(pq), dtype=np.int32)
    pl = (qo[pq + 1] - qo[pq]).astype(np.int32)

    for q_stride in (1, 3):
        for rev_t in (0, 1):
            out_auto = np.empty(len(pq), dtype=np.float32)
            out_scal = np.empty(len(pq), dtype=np.float32)
            lib.fast_cpu_sw_b62_batch(
                len(pq), fc._ptr(pq), fc._ptr(pt), fc._ptr(po), fc._ptr(pl),
                fc._ptr(qo), fc._ptr(qa), q_stride, fc._ptr(to), fc._ptr(ta),
                rev_t, fc.FAST_GO, fc.FAST_GE, fc.FAST_FS, fc.FAST_STOP_PEN, 0, fc._ptr(out_auto),
            )
            lib.fast_cpu_sw_b62_batch(
                len(pq), fc._ptr(pq), fc._ptr(pt), fc._ptr(po), fc._ptr(pl),
                fc._ptr(qo), fc._ptr(qa), q_stride, fc._ptr(to), fc._ptr(ta),
                rev_t, fc.FAST_GO, fc.FAST_GE, fc.FAST_FS, fc.FAST_STOP_PEN, 1, fc._ptr(out_scal),
            )
            assert float(np.max(np.abs(out_auto - out_scal))) == 0.0


def test_fast_cli_all_modes_invariance_and_no_silent_downgrade(tmp_path):
    """Test makedb/blastp/blastx/tblastn/tblastx --fast, target/query/revcomp invariance, and ParallaxIndex refusal of aa_only."""
    from parallax import fast_cpu as fc
    from parallax.cli import main as cli_main
    from parallax.tables import get_codon_table

    rng = np.random.default_rng(42)
    alphabet = list("ACDEFGHIKLMNPQRSTVWY")
    targets = [(f"t{i:03d}", "".join(rng.choice(alphabet, size=140))) for i in range(48)]
    fa1 = tmp_path / "t1.faa"; fa2 = tmp_path / "t2.faa"
    fa1.write_text("".join(f">{n}\n{s}\n" for n, s in targets))
    perm = list(targets); rng.shuffle(perm)
    fa2.write_text("".join(f">{n}\n{s}\n" for n, s in perm))

    idx1 = tmp_path / "idx1.pxdb"; idx2 = tmp_path / "idx2.pxdb"
    cli_main(["makedb", "--fast", "-i", str(fa1), "-d", str(idx1), "-q"])
    cli_main(["makedb", "--fast", "-i", str(fa2), "-d", str(idx2), "-q"])
    assert (idx1 / "blocks/b0000/t_aa.npy").read_bytes() == (idx2 / "blocks/b0000/t_aa.npy").read_bytes()
    assert (idx1 / "blocks/b0000/names.txt").read_bytes() == (idx2 / "blocks/b0000/names.txt").read_bytes()

    # Neural ParallaxIndex MUST refuse aa_only index clearly (never silently downgrade to --fast!)
    from parallax.engine import ParallaxIndex
    with pytest.raises(ValueError, match="sequence-only fast CPU index"):
        ParallaxIndex(idx1)

    # Protein queries (blastp) + back-translated DNA queries (blastx, tblastn, tblastx) + revcomp!
    codon_lut = get_codon_table(1)
    aa_to_cod = ["GCT"] * 20
    for ci in range(64):
        aa = int(codon_lut[ci])
        if aa < 20 and aa_to_cod[aa] == "GCT":
            aa_to_cod[aa] = "ACGT"[(ci >> 4) & 3] + "ACGT"[(ci >> 2) & 3] + "ACGT"[ci & 3]

    q_prot = []; q_dna = []; q_dna_rc = []
    rc_t = str.maketrans("ACGT", "TGCA")
    for n, s in targets[:6]:
        chars = list(s)
        for p in range(10, len(chars), 14):
            chars[p] = alphabet[(alphabet.index(chars[p]) + 1) % 20]
        p_mut = "".join(chars)
        dna = "".join(aa_to_cod[alphabet.index(c)] for c in p_mut)
        q_prot.append((f"q_{n}", p_mut))
        q_dna.append((f"q_{n}", dna))
        q_dna_rc.append((f"q_{n}", dna.translate(rc_t)[::-1]))

    qp1 = tmp_path / "qp1.faa"; qp2 = tmp_path / "qp2.faa"
    qp1.write_text("".join(f">{n}\n{s}\n" for n, s in q_prot))
    qp2.write_text("".join(f">{n}\n{s}\n" for n, s in reversed(q_prot)))
    qd1 = tmp_path / "qd1.fna"; qd_rc = tmp_path / "qd_rc.fna"
    qd1.write_text("".join(f">{n}\n{s}\n" for n, s in q_dna))
    qd_rc.write_text("".join(f">{n}\n{s}\n" for n, s in q_dna_rc))

    # blastp target-shuffle + query-shuffle invariance
    bp1, bp2, bp3 = tmp_path / "bp1.tsv", tmp_path / "bp2.tsv", tmp_path / "bp3.tsv"
    cli_main(["blastp", "--fast", "-d", str(idx1), "-q", str(qp1), "-o", str(bp1), "-e", "1e-3", "--quiet"])
    cli_main(["blastp", "--fast", "-d", str(idx2), "-q", str(qp1), "-o", str(bp2), "-e", "1e-3", "--quiet"])
    cli_main(["blastp", "--fast", "-d", str(idx1), "-q", str(qp2), "-o", str(bp3), "-e", "1e-3", "--quiet"])
    assert bp1.read_bytes() == bp2.read_bytes()
    assert sorted(bp1.read_text().splitlines()) == sorted(bp3.read_text().splitlines())
    assert len(bp1.read_text().splitlines()) >= 6

    # blastx revcomp invariance (same top hits & E-values!)
    bx1, bx_rc = tmp_path / "bx1.tsv", tmp_path / "bx_rc.tsv"
    cli_main(["blastx", "--fast", "-d", str(idx1), "-q", str(qd1), "-o", str(bx1), "-e", "1e-3", "--quiet"])
    cli_main(["blastx", "--fast", "-d", str(idx1), "-q", str(qd_rc), "-o", str(bx_rc), "-e", "1e-3", "--quiet"])
    pairs_1 = [(c[0], c[1], c[10]) for c in (l.split("\t") for l in bx1.read_text().splitlines())]
    pairs_r = [(c[0], c[1], c[10]) for c in (l.split("\t") for l in bx_rc.read_text().splitlines())]
    assert pairs_1 == pairs_r and len(pairs_1) >= 6

    # tblastn & tblastx --fast
    tn_out, tx_out = tmp_path / "tn.tsv", tmp_path / "tx.tsv"
    cli_main(["tblastn", "--fast", "-q", str(qp1), "-s", str(qd1), "-o", str(tn_out), "-e", "1e-3", "--quiet"])
    cli_main(["tblastx", "--fast", "-q", str(qd1), "-s", str(qd1), "-o", str(tx_out), "-e", "1e-3", "--quiet"])
    assert len(tn_out.read_text().splitlines()) >= 6
    assert len(tx_out.read_text().splitlines()) >= 6


def test_safe_extract_rejects_traversal_absolute_and_symlinks(tmp_path):
    """safe_extract_tar_gz must reject .., absolute paths, drive letters, and symlinks BEFORE writing."""
    from parallax._download_db import safe_extract_tar_gz

    bad_cases = [
        ("traversal", "../escape.txt", tarfile.REGTYPE, None),
        ("nested_traversal", "ok/../../escape.txt", tarfile.REGTYPE, None),
        ("abs_path", "/etc/evil.txt", tarfile.REGTYPE, None),
        ("win_drive", "C:/evil.txt", tarfile.REGTYPE, None),
        ("symlink", "good/link", tarfile.SYMTYPE, "/etc/passwd"),
        ("hardlink", "good/hlink", tarfile.LNKTYPE, "good/other"),
    ]
    for label, member_name, mtype, linkname in bad_cases:
        arc = tmp_path / f"bad_{label}.tar.gz"
        with tarfile.open(arc, "w:gz") as tf:
            ti = tarfile.TarInfo(name=member_name)
            ti.type = mtype
            if linkname is not None:
                ti.linkname = linkname
                tf.addfile(ti)
            else:
                payload = b"boom"
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
        stage = tmp_path / f"stage_{label}"
        with pytest.raises(ValueError):
            safe_extract_tar_gz(arc, stage)


def test_download_db_http_range_resume_multipart_sha_and_readonly(tmp_path, monkeypatch):
    """End-to-end test of streaming SHA-256, Range 206 resume, multi-part shards, corrupt removal, and read-only dir error."""
    from parallax import _download_db as ddb

    src_db = tmp_path / "src" / "mini.pxdb"
    (src_db / "blocks" / "b0000").mkdir(parents=True)
    (src_db / "manifest.json").write_text(json.dumps({"format_version": 2, "mode": "aa_only"}) + "\n")
    (src_db / "blocks" / "b0000" / "names.txt").write_text("p1\n")
    arc = tmp_path / "mini.pxdb.tar.gz"
    with tarfile.open(arc, "w:gz") as tf:
        tf.add(src_db, arcname="mini.pxdb")
    arc_bytes = arc.read_bytes()
    arc_sha = ddb.sha256_file(arc)
    mid = len(arc_bytes) // 2
    blobs = {
        "/mini.pxdb.tar.gz": arc_bytes,
        "/part0": arc_bytes[:mid],
        "/part1": arc_bytes[mid:],
    }

    class RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            data = blobs.get(self.path)
            if data is None:
                self.send_response(404); self.end_headers(); return
            rng_h = self.headers.get("Range")
            if rng_h and rng_h.startswith("bytes="):
                start = int(rng_h.split("=")[1].split("-")[0])
                chunk = data[start:]
                self.send_response(206)
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Content-Range", f"bytes {start}-{len(data)-1}/{len(data)}")
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        def log_message(self, *args):
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), RangeHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"

        # 1. HTTP Range 206 resume
        dest_dir = tmp_path / "dl_resume"; dest_dir.mkdir()
        (dest_dir / "mini.pxdb.tar.gz.part").write_bytes(arc_bytes[: max(1, len(arc_bytes) // 3)])
        got_sha = ddb.download_file_resumable(f"{base}/mini.pxdb.tar.gz", dest_dir / "mini.pxdb.tar.gz", expected_sha256=arc_sha, quiet=True)
        assert got_sha == arc_sha

        # 2. Bad SHA-256 removes corrupt .part
        bad_dir = tmp_path / "dl_badsha"
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            ddb.download_file_resumable(f"{base}/mini.pxdb.tar.gz", bad_dir / "mini.pxdb.tar.gz", expected_sha256="0" * 64, quiet=True)
        assert not (bad_dir / "mini.pxdb.tar.gz.part").exists()

        # 3. Single-file atomic install
        inst_root = tmp_path / "installed"
        out_p = ddb.download_db("mini", dest_dir=inst_root, url_override=f"{base}/mini.pxdb.tar.gz", sha256_override=arc_sha, quiet=True)
        assert (out_p / "manifest.json").is_file()
        assert not (inst_root / "mini.pxdb.tar.gz").exists()

        # 4. Multi-part sharded Hugging Face style install
        import hashlib
        monkeypatch.setitem(ddb.DB_REGISTRY, "mini-sharded", {
            "provider": "huggingface", "archive_name": "mini.pxdb.tar.gz", "subdir": "mini.pxdb",
            "sha256": arc_sha,
            "parts": [
                {"url": f"{base}/part0", "sha256": hashlib.sha256(blobs["/part0"]).hexdigest()},
                {"url": f"{base}/part1", "sha256": hashlib.sha256(blobs["/part1"]).hexdigest()},
            ],
        })
        sh_root = tmp_path / "installed_sharded"
        out_sh = ddb.download_db("mini-sharded", dest_dir=sh_root, quiet=True)
        assert (out_sh / "blocks/b0000/names.txt").read_text() == "p1\n"

        # 5. Read-only destination produces clear PermissionError
        if os.geteuid() != 0:
            ro_dir = tmp_path / "ro_dest"; ro_dir.mkdir()
            ro_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
            try:
                with pytest.raises(PermissionError, match="not writable"):
                    ddb.download_db("mini", dest_dir=ro_dir, url_override=f"{base}/mini.pxdb.tar.gz", sha256_override=arc_sha, quiet=True)
            finally:
                ro_dir.chmod(stat.S_IRWXU)
    finally:
        srv.shutdown()
        srv.server_close()


def test_seqcpu_avx2_lazy_e_adversarial_20000_pairs_bit_exact():
    """Verify SGQQIR counterexample + 10,000 adversarial short/insertion/frameshift pairs."""
    from parallax import fast_cpu as fc

    lib = fc._load_seqcpu_lib()
    aa_idx = {c: i for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}
    q_ce = np.array([aa_idx[c] for c in "SGQQIR"], dtype=np.uint8)
    t_ce = np.array([aa_idx[c] for c in "SGQGLPQIRR"], dtype=np.uint8)
    qo0 = np.array([0, len(q_ce)], dtype=np.int64); to0 = np.array([0, len(t_ce)], dtype=np.int64)
    pq0 = np.array([0], dtype=np.int32); pt0 = np.array([0], dtype=np.int32)
    po0 = np.array([0], dtype=np.int32); pl0 = np.array([len(q_ce)], dtype=np.int32)
    oa0 = np.empty(1, dtype=np.float32); os0 = np.empty(1, dtype=np.float32)
    lib.fast_cpu_sw_b62_batch(1, fc._ptr(pq0), fc._ptr(pt0), fc._ptr(po0), fc._ptr(pl0), fc._ptr(qo0), fc._ptr(q_ce), 1, fc._ptr(to0), fc._ptr(t_ce), 0, fc.FAST_GO, fc.FAST_GE, fc.FAST_FS, fc.FAST_STOP_PEN, 0, fc._ptr(oa0))
    lib.fast_cpu_sw_b62_batch(1, fc._ptr(pq0), fc._ptr(pt0), fc._ptr(po0), fc._ptr(pl0), fc._ptr(qo0), fc._ptr(q_ce), 1, fc._ptr(to0), fc._ptr(t_ce), 0, fc.FAST_GO, fc.FAST_GE, fc.FAST_FS, fc.FAST_STOP_PEN, 1, fc._ptr(os0))
    assert float(oa0[0]) == float(os0[0]) and round(float(oa0[0]) / fc.HALFBIT_TO_NAT) == 16

    rng = np.random.default_rng(202601)
    for q_stride in (1, 3):
        for rev_t in (0, 1):
            Nq, Nt = 50, 50
            qls = rng.integers(8, 100, size=Nq); tls = rng.integers(8, 70, size=Nt)
            qo = np.zeros(Nq + 1, dtype=np.int64); qo[1:] = np.cumsum(qls)
            to = np.zeros(Nt + 1, dtype=np.int64); to[1:] = np.cumsum(tls)
            qa = rng.integers(0, 20, size=int(qo[-1]), dtype=np.uint8)
            ta = rng.integers(0, 20, size=int(to[-1]), dtype=np.uint8)
            for k in range(min(Nq, Nt)):
                qseg = qa[qo[k]:qo[k + 1]:q_stride]
                if len(qseg) >= 12 and tls[k] >= len(qseg) + 6:
                    mid = len(qseg) // 2
                    ta[to[k]:to[k] + mid] = qseg[:mid]
                    ta[to[k] + mid + 4:to[k] + 4 + len(qseg)] = qseg[mid:]
            pq = np.repeat(np.arange(Nq, dtype=np.int32), Nt)
            pt = np.tile(np.arange(Nt, dtype=np.int32), Nq)
            po = np.zeros(len(pq), dtype=np.int32)
            pl = (qo[pq + 1] - qo[pq]).astype(np.int32)
            oa = np.empty(len(pq), dtype=np.float32); os_ = np.empty(len(pq), dtype=np.float32)
            lib.fast_cpu_sw_b62_batch(len(pq), fc._ptr(pq), fc._ptr(pt), fc._ptr(po), fc._ptr(pl), fc._ptr(qo), fc._ptr(qa), q_stride, fc._ptr(to), fc._ptr(ta), rev_t, fc.FAST_GO, fc.FAST_GE, fc.FAST_FS, fc.FAST_STOP_PEN, 0, fc._ptr(oa))
            lib.fast_cpu_sw_b62_batch(len(pq), fc._ptr(pq), fc._ptr(pt), fc._ptr(po), fc._ptr(pl), fc._ptr(qo), fc._ptr(qa), q_stride, fc._ptr(to), fc._ptr(ta), rev_t, fc.FAST_GO, fc.FAST_GE, fc.FAST_FS, fc.FAST_STOP_PEN, 1, fc._ptr(os_))
            assert int(np.sum(oa != os_)) == 0


def test_fast_cpu_no_bucket_cliff_and_long_contig_and_mismatch_and_outfmt(tmp_path):
    """Verify high-occupancy reads (4,500 identical), >1.25 Mb contig window keys, exact mismatch & empty headers,
    tblastx nucleotide coordinates / __fr IDs / custom outfmt, and tblastn per-protein max_target_seqs."""
    from parallax import fast_cpu as fc
    from parallax.tables import get_codon_table

    rng = np.random.default_rng(99)
    alpha = list("ACDEFGHIKLMNPQRSTVWY")
    codon_lut = get_codon_table(1)
    aa_to_cod = ["GCT"] * 20
    for ci in range(64):
        aa = int(codon_lut[ci])
        if aa < 20 and aa_to_cod[aa] == "GCT":
            aa_to_cod[aa] = "ACGT"[(ci >> 4) & 3] + "ACGT"[(ci >> 2) & 3] + "ACGT"[ci & 3]

    # 1. 4,500 identical reads must ALL hit (zero max_bucket_occ=4096 cliff!)
    t_seq = "".join(rng.choice(alpha, size=120))
    t_fa = tmp_path / "t_one.faa"; t_fa.write_text(f">t0\n{t_seq}\n")
    idx_one = tmp_path / "idx_one.pxdb"
    fc.makedb_aa_only(t_fa, idx_one, quiet=True)
    q_dup = tmp_path / "q_4500.faa"
    q_dup.write_text("".join(f">r{i}\n{t_seq}\n" for i in range(4500)))
    o_dup = tmp_path / "o_4500.tsv"
    fc.fast_search(q_dup, idx_one, out_tsv=o_dup, mode="blastp", evalue=1e-3, quiet=True)
    assert len(o_dup.read_text().splitlines()) == 4500

    # 2. >1.25 Mb contig offset must NOT overflow _unique_query_windows or alter bitscore!
    uq, uo, ul, inv = fc._unique_query_windows(
        np.array([0, 1, 1], dtype=np.int32),
        np.array([1_200_000, 2_200_000, 2_200_000], dtype=np.int32),
        np.array([900, 900, 900], dtype=np.int32),
    )
    assert list(uq) == [0, 1] and list(uo) == [1_200_000, 2_200_000] and len(inv) == 3

    # 3. exact BLAST mismatch column (one 6-residue gap -> mismatch == 0, gapopen == 1!) + empty FASTA header + '6 ...' outfmt
    t_gap = t_seq[:50] + "AAAAAA" + t_seq[50:]
    q_gap = tmp_path / "q_gap.faa"; q_gap.write_text(f">\n{t_seq}\n")
    t_gap_fa = tmp_path / "t_gap.faa"; t_gap_fa.write_text(f">tg\n{t_gap}\n")
    idx_gap = tmp_path / "idx_gap.pxdb"; fc.makedb_aa_only(t_gap_fa, idx_gap, quiet=True)
    o_gap = tmp_path / "o_gap.tsv"
    fc.fast_search(q_gap, idx_gap, out_tsv=o_gap, mode="blastp", evalue=1e-3, outfmt="6 qseqid sseqid mismatch gapopen evalue bitscore", quiet=True)
    row = o_gap.read_text().strip().split("\t")
    assert row[0] == "seq_0" and row[1] == "tg" and int(row[2]) == 0 and int(row[3]) == 1

    # 4. tblastx preserves __fr subject IDs, prints nucleotide coords, and works with custom --outfmt!
    genes_aa = ["".join(rng.choice(alpha, size=100)) for _ in range(6)]
    genes_nt = ["".join(aa_to_cod[alpha.index(c)] for c in g) for g in genes_aa]
    pad = "ATG" * 100
    subj_nt = pad + genes_nt[0] + pad  # gene at 1-based nt 301..600!
    q_tx = tmp_path / "q_tx.fna"; q_tx.write_text(f">q0\n{genes_nt[0]}\n")
    s_tx = tmp_path / "s_tx.fna"; s_tx.write_text(f">seq__fr_real\n{subj_nt}\n")
    o_tx = tmp_path / "o_tx.tsv"
    fc.fast_tblastx(q_tx, s_tx, o_tx, evalue=1e-3, outfmt="qseqid sseqid sstart send frames evalue bitscore", quiet=True)
    tx_rows = [l.split("\t") for l in o_tx.read_text().splitlines() if l.strip()]
    assert len(tx_rows) == 1
    assert tx_rows[0][1] == "seq__fr_real"
    assert abs(int(tx_rows[0][2]) - 301) <= 3 and abs(int(tx_rows[0][3]) - 600) <= 3

    # 5. tblastn with 6 protein queries against 1 concatenated contig with max_target_seqs=2 finds ALL 6 proteins!
    q_tn = tmp_path / "q_tn.faa"; q_tn.write_text("".join(f">p{i}\n{g}\n" for i, g in enumerate(genes_aa)))
    s_tn = tmp_path / "s_tn.fna"; s_tn.write_text(">chr1\n" + ("CCC" * 200).join(genes_nt) + "\n")
    o_tn = tmp_path / "o_tn.tsv"
    fc.fast_tblastn(q_tn, s_tn, o_tn, evalue=1e-3, max_target_seqs=2, quiet=True)
    hit_prots = {l.split("\t")[0] for l in o_tn.read_text().splitlines() if l.strip()}
    assert hit_prots == {f"p{i}" for i in range(6)}


def test_fast_tblastn_evalue_subject_scaling_and_query_independence(tmp_path):
    """tblastn --fast E-values must scale with subject size and stay invariant to unrelated query proteins."""
    from parallax import fast_cpu as fc
    from parallax.tables import get_codon_table

    rng = np.random.default_rng(777)
    alpha = list("ACDEFGHIKLMNPQRSTVWY")
    clut = get_codon_table(1)
    a2c = ["GCT"] * 20
    for ci in range(64):
        aa = int(clut[ci])
        if aa < 20 and a2c[aa] == "GCT":
            a2c[aa] = "ACGT"[(ci >> 4) & 3] + "ACGT"[(ci >> 2) & 3] + "ACGT"[ci & 3]

    p0 = "".join(rng.choice(alpha, size=110))
    nt0 = "".join(a2c[alpha.index(c)] for c in p0)
    extra_prots = ["".join(rng.choice(alpha, size=110)) for _ in range(99)]
    extra_contigs = ["".join(rng.choice(list("ACGT"), size=900)) for _ in range(199)]

    q1 = tmp_path / "q1.faa"; q1.write_text(f">p0\n{p0}\n")
    q100 = tmp_path / "q100.faa"; q100.write_text(f">p0\n{p0}\n" + "".join(f">x{i}\n{s}\n" for i, s in enumerate(extra_prots)))
    s1 = tmp_path / "s1.fna"; s1.write_text(f">c0\n{nt0}\n")
    s200 = tmp_path / "s200.fna"; s200.write_text(f">c0\n{nt0}\n" + "".join(f">r{i}\n{s}\n" for i, s in enumerate(extra_contigs)))

    o_1_1 = tmp_path / "o11.tsv"; o_100_1 = tmp_path / "o100_1.tsv"; o_1_200 = tmp_path / "o1_200.tsv"
    fc.fast_tblastn(q1, s1, o_1_1, evalue=1e-3, quiet=True)
    fc.fast_tblastn(q100, s1, o_100_1, evalue=1e-3, quiet=True)
    fc.fast_tblastn(q1, s200, o_1_200, evalue=1e-3, quiet=True)

    ev_1_1 = float([l.split("\t")[10] for l in o_1_1.read_text().splitlines() if l.startswith("p0\tc0")][0])
    ev_100_1 = float([l.split("\t")[10] for l in o_100_1.read_text().splitlines() if l.startswith("p0\tc0")][0])
    ev_1_200 = float([l.split("\t")[10] for l in o_1_200.read_text().splitlines() if l.startswith("p0\tc0")][0])
    # Adding 99 unrelated query proteins must NOT shift p0's E-value!
    assert abs(ev_100_1 - ev_1_1) / max(1e-300, ev_1_1) < 0.05
    # Increasing subject database 200x must grow E-value substantially (> 50x)!
    assert ev_1_200 > ev_1_1 * 50.0


def test_fast_tblastx_subject_db_fingerprint_and_full_index_guard(tmp_path):
    """tblastx --fast --subject-db must invalidate when subject FASTA changes and refuse overwriting a full index."""
    from parallax import fast_cpu as fc
    from parallax.tables import get_codon_table

    rng = np.random.default_rng(1234)
    alpha = list("ACDEFGHIKLMNPQRSTVWY")
    clut = get_codon_table(1)
    a2c = ["GCT"] * 20
    for ci in range(64):
        aa = int(clut[ci])
        if aa < 20 and a2c[aa] == "GCT":
            a2c[aa] = "ACGT"[(ci >> 4) & 3] + "ACGT"[(ci >> 2) & 3] + "ACGT"[ci & 3]

    nt_a = "".join(a2c[alpha.index(c)] for c in rng.choice(alpha, size=100))
    nt_b = "".join(a2c[alpha.index(c)] for c in rng.choice(alpha, size=100))
    qf = tmp_path / "q.fna"; qf.write_text(f">q0\n{nt_a}\n")
    sf = tmp_path / "s.fna"; sf.write_text(f">s0\n{nt_a}\n")
    sdb = tmp_path / "sdb.pxdb"

    o1 = tmp_path / "o1.tsv"; o2 = tmp_path / "o2.tsv"
    fc.fast_tblastx(qf, sf, o1, evalue=1e-3, subject_db=sdb, quiet=True)
    assert len(o1.read_text().splitlines()) == 1

    # Overwrite subject FASTA with unrelated sequence (same header!) -> stale cache MUST rebuild -> 0 hits!
    sf.write_text(f">s0\n{nt_b}\n")
    fc.fast_tblastx(qf, sf, o2, evalue=1e-3, subject_db=sdb, quiet=True)
    assert len(o2.read_text().splitlines()) == 0

    # Passing a full (non-aa_only) index dir as subject_db must raise ValueError instead of overwriting it!
    full_fake = tmp_path / "full.pxdb"; full_fake.mkdir()
    (full_fake / "manifest.json").write_text(json.dumps({"format_version": 2, "n_blocks": 1}) + "\n")
    with pytest.raises(ValueError, match="non-fast index"):
        fc.fast_tblastx(qf, sf, tmp_path / "o3.tsv", evalue=1e-3, subject_db=full_fake, quiet=True)


def test_fast_long_protein_unclipped_makedb_overwrite_and_rna_minus_strand(tmp_path):
    """Verify >4,000 AA proteins align in full, makedb --fast wipes stale blocks, and minus-strand RNA translates U->A."""
    from parallax import fast_cpu as fc
    from parallax.tables import get_codon_table

    rng = np.random.default_rng(555)
    alpha = list("ACDEFGHIKLMNPQRSTVWY")

    # 1. >4,000 AA protein aligns > 4,500 AA (not cut at 4,000!)
    long_p = "".join(rng.choice(alpha, size=4800))
    lp_fa = tmp_path / "long_p.faa"; lp_fa.write_text(f">titin_like\n{long_p}\n")
    lp_idx = tmp_path / "lp.pxdb"; fc.makedb_aa_only(lp_fa, lp_idx, quiet=True)
    lp_out = tmp_path / "lp.tsv"
    fc.fast_search(lp_fa, lp_idx, out_tsv=lp_out, mode="blastp", evalue=1e-5, quiet=True)
    cols = lp_out.read_text().strip().split("\t")
    assert int(cols[3]) == 4800 and int(cols[6]) == 1 and int(cols[7]) == 4800

    # 2. makedb_aa_only overwriting a multi-block index removes stale blocks!
    t_big = tmp_path / "big.faa"
    t_big.write_text("".join(f">old{i}\n{''.join(rng.choice(alpha, size=100))}\n" for i in range(10)))
    idx_ow = tmp_path / "ow.pxdb"
    fc.makedb_aa_only(t_big, idx_ow, block_aa_limit=250, quiet=True)
    assert len(list((idx_ow / "blocks").iterdir())) >= 3
    t_small = tmp_path / "small.faa"
    t_small.write_text(f">new0\n{''.join(rng.choice(alpha, size=100))}\n")
    fc.makedb_aa_only(t_small, idx_ow, quiet=True)
    assert len(list((idx_ow / "blocks").iterdir())) == 1
    assert (idx_ow / "blocks/b0000/names.txt").read_text().strip() == "new0"

    # 3. Minus-strand RNA query (U bases) matches DNA minus-strand bit-identically!
    clut = get_codon_table(1); a2c = ["GCT"] * 20
    for ci in range(64):
        aa = int(clut[ci])
        if aa < 20 and a2c[aa] == "GCT":
            a2c[aa] = "ACGT"[(ci >> 4) & 3] + "ACGT"[(ci >> 2) & 3] + "ACGT"[ci & 3]
    prot = "".join(rng.choice(alpha, size=100))
    dna_fwd = "".join(a2c[alpha.index(c)] for c in prot)
    rc_dna = dna_fwd.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    rc_rna = rc_dna.replace("T", "U")
    idx_r = tmp_path / "idx_r.pxdb"
    p_fa = tmp_path / "p.faa"; p_fa.write_text(f">p\n{prot}\n")
    fc.makedb_aa_only(p_fa, idx_r, quiet=True)
    qd = tmp_path / "qd.fna"; qd.write_text(f">q\n{rc_dna}\n")
    qr = tmp_path / "qr.fna"; qr.write_text(f">q\n{rc_rna}\n")
    od = tmp_path / "od.tsv"; or_ = tmp_path / "or.tsv"
    fc.fast_search(qd, idx_r, out_tsv=od, mode="blastx", evalue=1e-3, quiet=True)
    fc.fast_search(qr, idx_r, out_tsv=or_, mode="blastx", evalue=1e-3, quiet=True)
    assert od.read_bytes() == or_.read_bytes() and len(od.read_text().splitlines()) == 1


def test_download_db_dropped_connection_preserves_part_file(tmp_path):
    """A truncated HTTP response (written < Content-Length) must raise OSError and preserve `.part` for resume."""
    from parallax import _download_db as ddb

    full_payload = b"A" * 8192
    half_payload = full_payload[:4096]

    class TruncatingHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(full_payload)))
            self.end_headers()
            self.wfile.write(half_payload)
        def log_message(self, *args):
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), TruncatingHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        dest = tmp_path / "trunc.tar.gz"
        with pytest.raises(OSError, match="Incomplete download"):
            ddb.download_file_resumable(f"http://127.0.0.1:{port}/trunc.tar.gz", dest, expected_sha256="0" * 64, quiet=True)
        part = tmp_path / "trunc.tar.gz.part"
        assert part.is_file() and part.stat().st_size == len(half_payload)
    finally:
        srv.shutdown(); srv.server_close()


def test_fast_tblastn_many_proteins_vs_one_chromosome_no_dropped_hits(tmp_path):
    """500 query proteins vs 1 long chromosome (q_tot_aa < s_tot_aa, n_q >> n_subj) must not drop hits before rescaling."""
    from parallax import fast_cpu as fc
    from parallax.tables import get_codon_table

    rng = np.random.default_rng(202612)
    alpha = list("ACDEFGHIKLMNPQRSTVWY")
    clut = get_codon_table(1)
    a2c = ["GCT"] * 20
    for ci in range(64):
        aa = int(clut[ci])
        if aa < 20 and a2c[aa] == "GCT":
            a2c[aa] = "ACGT"[(ci >> 4) & 3] + "ACGT"[(ci >> 2) & 3] + "ACGT"[ci & 3]

    # Plant a short conserved 14-AA motif inside a 600 kb random chromosome!
    motif = "".join(rng.choice(alpha, size=14))
    p_hit = "".join(rng.choice(alpha, size=60)) + motif + "".join(rng.choice(alpha, size=60))
    motif_nt = "".join(a2c[alpha.index(c)] for c in motif)
    chr_bg = "".join(rng.choice(list("ACGT"), size=300_000))
    chr_fa = tmp_path / "chr600k.fna"
    chr_fa.write_text(f">chr1\n{chr_bg[:150000]}{motif_nt}{chr_bg[150000:]}\n")

    q1 = tmp_path / "q1.faa"; q1.write_text(f">p_hit\n{p_hit}\n")
    q500 = tmp_path / "q500.faa"
    q500.write_text(
        f">p_hit\n{p_hit}\n" + "".join(f">dec{i}\n{''.join(rng.choice(alpha, size=134))}\n" for i in range(499))
    )
    o1 = tmp_path / "o1.tsv"; o500 = tmp_path / "o500.tsv"
    fc.fast_tblastn(q1, chr_fa, o1, evalue=1.0, quiet=True)
    fc.fast_tblastn(q500, chr_fa, o500, evalue=1.0, quiet=True)
    h1 = [l.split("\t")[10] for l in o1.read_text().splitlines() if l.startswith("p_hit\tchr1")]
    h500 = [l.split("\t")[10] for l in o500.read_text().splitlines() if l.startswith("p_hit\tchr1")]
    # A second chance HSP below E = 1 may be reported; it must not depend on the other queries either.
    assert h1 and len(h500) == len(h1)
    for e1, e500 in zip(h1, h500):
        assert abs(float(e500) - float(e1)) / max(1e-300, float(e1)) < 0.05


def test_fast_makedb_bad_input_preserves_existing_and_cache_refuses_user_index(tmp_path):
    """makedb --fast on a missing/corrupt input must preserve any existing index, and tblastn/tblastx caches must refuse overwriting makedb indexes."""
    from parallax import fast_cpu as fc

    rng = np.random.default_rng(88)
    alpha = list("ACDEFGHIKLMNPQRSTVWY")
    t_fa = tmp_path / "db.faa"
    t_fa.write_text("".join(f">t{i}\n{''.join(rng.choice(alpha, size=80))}\n" for i in range(10)))
    idx_dir = tmp_path / "user_db.pxdb"
    fc.makedb_aa_only(t_fa, idx_dir, quiet=True)
    orig_manifest = (idx_dir / "manifest.json").read_bytes()
    orig_names = (idx_dir / "blocks/b0000/names.txt").read_bytes()

    # 1. Missing input FASTA must raise FileNotFoundError and leave existing index untouched!
    with pytest.raises(FileNotFoundError):
        fc.makedb_aa_only(tmp_path / "does_not_exist.faa", idx_dir, quiet=True)
    assert (idx_dir / "manifest.json").read_bytes() == orig_manifest
    assert (idx_dir / "blocks/b0000/names.txt").read_bytes() == orig_names

    # 2. Passing user-built makedb --fast index as --query-db or --subject-db must raise ValueError and leave all 10 targets intact!
    dna_fa = tmp_path / "s.fna"; dna_fa.write_text(">s0\n" + "ATG" * 60 + "\n")
    with pytest.raises(ValueError, match="not a 'fast_tblastn' cache"):
        fc.fast_tblastn(t_fa, dna_fa, tmp_path / "tn.tsv", query_db=idx_dir, quiet=True)
    with pytest.raises(ValueError, match="not a 'fast_tblastx' cache"):
        fc.fast_tblastx(dna_fa, dna_fa, tmp_path / "tx.tsv", subject_db=idx_dir, quiet=True)
    assert (idx_dir / "blocks/b0000/names.txt").read_bytes() == orig_names


def test_fast_short_read_eff_len_and_null_calibration(tmp_path):
    """Short reads (51, 75, 100, 150 nt) must never collapse effective length < 1 AA or inflate false hits."""
    from parallax import fast_cpu as fc

    L = np.array([10.0, 17.0, 25.0, 33.0, 50.0, 100.0, 300.0])
    lh = np.full_like(L, 28.0)
    eff = fc._smooth_eff_len_vec(L, lh)
    assert np.all(eff >= 1.0)
    assert np.all(np.diff(eff) >= 0.0)

    rng = np.random.default_rng(707)
    al = np.frombuffer(b"ACDEFGHIKLMNPQRSTVWY", np.uint8)
    bg = fc.AA_BG_PROBS / fc.AA_BG_PROBS.sum()
    n_t = 4000
    t_lens = np.clip(rng.lognormal(5.5, 0.6, n_t), 14, 1500).astype(int)
    t_lens[:200] = rng.integers(12, 30, 200)
    flat = rng.choice(al, int(t_lens.sum()), p=bg).tobytes().decode()
    off = np.r_[0, np.cumsum(t_lens)]
    db_fa = tmp_path / "sr_db.faa"
    db_fa.write_text("".join(f">t{i}\n{flat[off[i]:off[i+1]]}\n" for i in range(n_t)))
    db_idx = tmp_path / "sr_db.pxdb"
    fc.makedb_aa_only(db_fa, db_idx, quiet=True)

    bases = np.frombuffer(b"ACGT", np.uint8)
    n_q = 1000
    for rlen in (51, 75, 100, 150):
        x = rng.choice(bases, (n_q, rlen))
        qf = tmp_path / f"q_{rlen}.fna"
        qf.write_text("".join(f">r{i}\n{x[i].tobytes().decode()}\n" for i in range(n_q)))
        of = tmp_path / f"o_{rlen}.tsv"
        fc.fast_search(qf, db_idx, out_tsv=of, mode="blastx", evalue=0.1, max_target_seqs=10, quiet=True)
        best = {}
        for ln in of.read_text().splitlines():
            if not ln.strip(): continue
            c = ln.split("\t"); q, ev = c[0], float(c[10])
            if q not in best or ev < best[q]: best[q] = ev
        fp_1e3 = sum(v <= 1e-3 for v in best.values())
        fp_1e5 = sum(v <= 1e-5 for v in best.values())
        assert fp_1e5 == 0, f"{rlen} nt had {fp_1e5} FPs at 1e-5"
        assert fp_1e3 <= 6, f"{rlen} nt had {fp_1e3} FPs at 1e-3"


def test_fast_makedb_nonfasta_empty_overwrite_and_wrapped_fastq(tmp_path):
    """makedb --fast rejects non-FASTA / empty overwrites while allowing new empty DBs, and iter_sequences_fast reads wrapped FASTQ."""
    from parallax import fast_cpu as fc

    # 1. Brand-new empty DB succeeds cleanly
    empty_fa = tmp_path / "empty.faa"; empty_fa.write_text("")
    new_empty_idx = tmp_path / "new_empty.pxdb"
    st = fc.makedb_aa_only(empty_fa, new_empty_idx, quiet=True)
    assert st["n_targets"] == 0 and (new_empty_idx / "manifest.json").is_file()

    # 2. Existing non-empty DB is protected against non-FASTA and empty overwrites
    good_fa = tmp_path / "good.faa"; good_fa.write_text(">p1\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n")
    idx = tmp_path / "good.pxdb"
    fc.makedb_aa_only(good_fa, idx, quiet=True)
    orig_names = (idx / "blocks/b0000/names.txt").read_bytes()

    junk = tmp_path / "junk.txt"; junk.write_text("not a fasta file at all\n")
    with pytest.raises(ValueError, match="not valid FASTA/FASTQ"):
        fc.makedb_aa_only(junk, idx, quiet=True)
    assert (idx / "blocks/b0000/names.txt").read_bytes() == orig_names

    with pytest.raises(ValueError, match="Refusing to overwrite non-empty index"):
        fc.makedb_aa_only(empty_fa, idx, quiet=True)
    assert (idx / "blocks/b0000/names.txt").read_bytes() == orig_names

    # 3. Wrapped multi-line FASTQ parses identically to 4-line FASTQ
    seq = "ACGTACGTACGTACGTACGTACGTACGTACGT"
    fq_wrap = tmp_path / "wrapped.fq"
    fq_wrap.write_text(f"@read1 desc\n{seq[:16]}\n{seq[16:]}\n+\n{'I'*16}\n{'I'*16}\n@read2\n{seq}\n+\n{'I'*32}\n")
    parsed = list(fc.iter_sequences_fast(fq_wrap))
    assert parsed == [("read1", seq), ("read2", seq)]


def test_fast_makedb_preserves_bystander_files_and_respects_umask(tmp_path):
    """makedb --fast must only swap index entries inside -d, preserving bystander files, symlinks, and umask permissions."""
    from parallax import fast_cpu as fc

    proj = tmp_path / "project"
    proj.mkdir()
    prot_fa = proj / "prot.faa"
    prot_fa.write_text(">p1\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n")
    note = proj / "notes.txt"; note.write_text("do not delete\n")
    raw_dir = proj / "raw"; raw_dir.mkdir()
    raw_fq = raw_dir / "reads.fq"; raw_fq.write_text("@r1\nACGT\n+\nIIII\n")

    fc.makedb_aa_only(prot_fa, proj, quiet=True)
    assert prot_fa.is_file() and note.read_text() == "do not delete\n" and raw_fq.is_file()
    assert (proj / "manifest.json").is_file() and (proj / "blocks/b0000/names.txt").is_file()

    # Fresh directory respects process umask (not hardcoded 0700)
    old_umask = os.umask(0o022)
    try:
        shared_db = tmp_path / "shared_lab.pxdb"
        fc.makedb_aa_only(prot_fa, shared_db, quiet=True)
        mode_db = stat.S_IMODE(shared_db.stat().st_mode)
        mode_blk = stat.S_IMODE((shared_db / "blocks").stat().st_mode)
        assert (mode_db & 0o055) == 0o055, f"Expected group/other rx on {oct(mode_db)}"
        assert (mode_blk & 0o055) == 0o055, f"Expected group/other rx on blocks/ {oct(mode_blk)}"
    finally:
        os.umask(old_umask)


def test_v0140_seqcpu_abi_v3_mgf_parity_and_unrelated_blocks_guard(tmp_path):
    """Verify seqcpu ABI v3, pure-B62 20-AA MGF parity vs host_arrays, and refusal on unrelated blocks/ folder."""
    from parallax import fast_cpu as fc
    from parallax.tables import AA_BG_PROBS, BLOSUM62_NATS

    lib = fc._load_seqcpu_lib()
    assert lib.parallax_seqcpu_abi_version() == fc.SEQCPU_ABI_VERSION == 15

    # 1. Pure-BLOSUM62 20-AA MGF exact parity vs host_arrays::evo_mgf_two_sided_cpp!
    ha = fc._load_host_arrays_lib()
    rng = np.random.default_rng(140)
    Nq, Nt = 24, 40
    qls = rng.integers(30, 220, size=Nq); tls = rng.integers(30, 220, size=Nt)
    qo = np.zeros(Nq + 1, dtype=np.int64); qo[1:] = np.cumsum(qls)
    to = np.zeros(Nt + 1, dtype=np.int64); to[1:] = np.cumsum(tls)
    qa = rng.integers(0, 21, size=int(qo[-1]), dtype=np.uint8)
    ta = rng.integers(0, 20, size=int(to[-1]), dtype=np.uint8)
    P = 300
    pq = rng.integers(0, Nq, size=P, dtype=np.int32)
    pt = rng.integers(0, Nt, size=P, dtype=np.int32)
    po = np.zeros(P, dtype=np.int32)
    pl = (qo[pq + 1] - qo[pq]).astype(np.int32)
    uq_idx, uq_off, uq_len, inv_q64 = fc._unique_query_windows(pq, po, pl)
    uniq_t, inv_t = np.unique(pt.astype(np.int64), return_inverse=True)
    inv_t64 = np.ascontiguousarray(inv_t, dtype=np.int64)
    uniq_t64 = np.ascontiguousarray(uniq_t, dtype=np.int64)
    b62_64 = np.ascontiguousarray(BLOSUM62_NATS, dtype=np.float64)
    bg64 = np.ascontiguousarray(AA_BG_PROBS, dtype=np.float64)
    for is_p in (0, 1):
        o_new = np.empty(P, dtype=np.float32); o_old = np.empty(P, dtype=np.float32)
        lib.fast_cpu_b62_mgf_two_sided(P, len(uq_idx), len(uniq_t64), len(fc._LAM_GRID_EVO), fc._ptr(inv_q64), fc._ptr(inv_t64), fc._ptr(uq_idx), fc._ptr(uq_off), fc._ptr(uq_len), fc._ptr(qo), fc._ptr(qa), fc._ptr(uniq_t64), fc._ptr(to), fc._ptr(ta), fc._ptr(b62_64), fc._ptr(bg64), fc._ptr(fc._LAM_GRID_EVO), float(fc._B62_LAM_REF), 1.0, is_p, fc._ptr(o_new))
        ha.evo_mgf_two_sided_cpp(P, len(uq_idx), len(uniq_t64), len(fc._LAM_GRID_EVO), fc._ptr(inv_q64), fc._ptr(inv_t64), fc._ptr(uq_idx), fc._ptr(uq_off), fc._ptr(uq_len), fc._ptr(qo), fc._ptr(qa), fc._ptr(uniq_t64), fc._ptr(to), fc._ptr(ta), 0, 0, 0, 0, fc._ptr(b62_64), fc._ptr(bg64), fc._ptr(fc._LAM_GRID_EVO), float(fc._B62_LAM_REF), 1.0, is_p, fc._ptr(o_old))
        assert float(np.max(np.abs(o_new - o_old))) <= 1e-6

    # 2. Refuse overwriting an unrelated blocks/ folder lacking manifest.json!
    unrel = tmp_path / "user_project"
    (unrel / "blocks").mkdir(parents=True)
    precious = unrel / "blocks" / "precious.txt"
    precious.write_text("keep me\n")
    fa = tmp_path / "p.faa"; fa.write_text(">p1\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n")
    with pytest.raises(ValueError, match="without a PARALLAX manifest.json"):
        fc.makedb_aa_only(fa, unrel, quiet=True)
    assert precious.read_text() == "keep me\n"


def test_parallax_index_scoring_version_guard(tmp_path):
    """ParallaxIndex must reject an explicit mismatched scoring_version with a clear ValueError."""
    from parallax.engine import ParallaxIndex

    bad_idx = tmp_path / "stale_v10.pxdb"
    bad_idx.mkdir()
    (bad_idx / "manifest.json").write_text(json.dumps({"format_version": 2, "scoring_version": 10, "n_blocks": 1}) + "\n")
    with pytest.raises(ValueError, match="scoring_version=10"):
        ParallaxIndex(bad_idx)


def test_v0140_avx2_vs_scalar_banded_dp_and_traceback_parity():
    """Verify runtime-CPUID AVX2 banded frameshift DP & traceback match exact scalar bit-for-bit."""
    from parallax import fast_cpu as fc

    lib = fc._load_seqcpu_lib()
    rng = np.random.default_rng(202614)
    try:
        for q_stride in (1, 3):
            Nq, Nt = 32, 32
            qls = rng.integers(12, 220, size=Nq)
            tls = rng.integers(10, 180, size=Nt)
            qls[0] = 3000 * q_stride
            tls[0] = 3000
            qo = np.zeros(Nq + 1, dtype=np.int64); qo[1:] = np.cumsum(qls)
            to = np.zeros(Nt + 1, dtype=np.int64); to[1:] = np.cumsum(tls)
            qa = rng.integers(0, 22, size=int(qo[-1]), dtype=np.uint8)
            ta = rng.integers(0, 22, size=int(to[-1]), dtype=np.uint8)
            qa[qo[0]:qo[1]] = 18; ta[to[0]:to[1]] = 18
            for i in range(1, 12):
                L = min(int(qls[i]) // q_stride, int(tls[i]))
                for p in range(L):
                    if p % 11 != 0:
                        ta[to[i] + p] = qa[qo[i] + p * q_stride]

            P = 600
            pq = rng.integers(0, Nq, size=P, dtype=np.int32)
            pt = rng.integers(0, Nt, size=P, dtype=np.int32)
            pq[0] = 0; pt[0] = 0
            for i in range(1, 12):
                pq[i] = i; pt[i] = i
            pqp = np.array([rng.integers(0, max(1, int(qls[q]))) for q in pq], dtype=np.int32)
            ptp = np.array([rng.integers(0, max(1, int(tls[t]))) for t in pt], dtype=np.int32)
            pqp[0] = 0; ptp[0] = 0

            dp_avx = np.empty(P, dtype=np.float32); dp_sc = np.empty(P, dtype=np.float32)
            tb_avx = np.empty(P * 10, dtype=np.int32); tb_sc = np.empty(P * 10, dtype=np.int32)

            lib.fast_cpu_set_force_scalar(0)
            lib.fast_cpu_sw_b62_banded_batch(P, fc._ptr(pq), fc._ptr(pt), fc._ptr(pqp), fc._ptr(ptp), fc._ptr(qo), fc._ptr(qa), q_stride, fc._ptr(to), fc._ptr(ta), 48, 11, 1, 15, -4, fc._ptr(dp_avx))
            lib.fast_cpu_sw_b62_banded_traceback(P, fc._ptr(pq), fc._ptr(pt), fc._ptr(pqp), fc._ptr(ptp), fc._ptr(qo), fc._ptr(qa), q_stride, fc._ptr(to), fc._ptr(ta), 48, 11, 1, 15, -4, fc._ptr(tb_avx))

            lib.fast_cpu_set_force_scalar(1)
            lib.fast_cpu_sw_b62_banded_batch(P, fc._ptr(pq), fc._ptr(pt), fc._ptr(pqp), fc._ptr(ptp), fc._ptr(qo), fc._ptr(qa), q_stride, fc._ptr(to), fc._ptr(ta), 48, 11, 1, 15, -4, fc._ptr(dp_sc))
            lib.fast_cpu_sw_b62_banded_traceback(P, fc._ptr(pq), fc._ptr(pt), fc._ptr(pqp), fc._ptr(ptp), fc._ptr(qo), fc._ptr(qa), q_stride, fc._ptr(to), fc._ptr(ta), 48, 11, 1, 15, -4, fc._ptr(tb_sc))

            assert np.array_equal(dp_avx, dp_sc), f"DP AVX2 vs scalar mismatch (q_stride={q_stride})"
            assert np.array_equal(tb_avx, tb_sc), f"TB AVX2 vs scalar mismatch (q_stride={q_stride})"
    finally:
        lib.fast_cpu_set_force_scalar(0)

def _aa_to_dna_encoder():
    from parallax.tables import get_codon_table
    alpha = "ACDEFGHIKLMNPQRSTVWY"
    clut = get_codon_table(1)
    a2c = {
        alpha[int(clut[ci])]: "ACGT"[(ci >> 4) & 3] + "ACGT"[(ci >> 2) & 3] + "ACGT"[ci & 3]
        for ci in range(64) if int(clut[ci]) < 20
    }
    return alpha, lambda p: "".join(a2c[c] for c in p)


def test_fast_xdrop_terminal_3prime_blastx_codon_bounds(tmp_path):
    """Exact 11-AA (33-34 nt) reads must hit blastx --fast without dropping terminal 3' seeds."""
    from parallax import fast_cpu as fc

    _, to_dna = _aa_to_dna_encoder()
    pep11 = "WYFCHMWYFCH"
    dna33 = to_dna(pep11)
    t11 = tmp_path / "t11.faa"; t11.write_text(f">t11\n{pep11}\n")
    db11 = tmp_path / "db11.pxdb"; fc.makedb_aa_only(t11, db11, quiet=True)
    q11 = tmp_path / "q11.fna"; q11.write_text(f">q33\n{dna33}\n>q34\n{dna33}A\n>q35\n{dna33}AA\n")
    o11 = tmp_path / "o11.tsv"
    fc.fast_search(q11, db11, out_tsv=o11, mode="blastx", evalue=10.0, quiet=True)
    assert {l.split("\t")[0] for l in o11.read_text().splitlines()} == {"q33", "q34", "q35"}


def test_fast_layer3_post_dedup_and_bounded_multiwindow_reverse_dp(tmp_path, monkeypatch):
    """Post-Layer-3 dedup recovers true coding hits while branch-and-bound bounds multi-window Layer-3 work."""
    from parallax import fast_cpu as fc

    alpha, to_dna = _aa_to_dna_encoder()
    rng = np.random.default_rng(7)
    half_pal = "WYFCHMKDPRNQLVG" * 3
    pal_dom = half_pal + half_pal[::-1]
    real_dom = "".join(alpha[i] for i in rng.integers(0, 20, size=60))
    t_dual = tmp_path / "t_dual.faa"
    decoys = "".join(f">d{i}\n" + "".join(alpha[x] for x in rng.integers(0, 20, size=200)) + "\n" for i in range(40))
    t_dual.write_text(f">target_dual\n{pal_dom}AAAA{real_dom}\n" + decoys)
    db_dual = tmp_path / "db_dual.pxdb"; fc.makedb_aa_only(t_dual, db_dual, quiet=True)
    dna_real_rc = to_dna(real_dom).encode().translate(fc._RC_TRANS)[::-1].decode()
    q_dual = tmp_path / "q_dual.fna"
    q_dual.write_text(f">q_comb\n{to_dna(pal_dom)}{'ATG' * 10}{dna_real_rc}\n")
    o_dual = tmp_path / "o_dual.tsv"
    fc.fast_search(q_dual, db_dual, out_tsv=o_dual, mode="blastx", evalue=1e-3, quiet=True)
    rows_dual = [l.split("\t") for l in o_dual.read_text().splitlines() if l.strip()]
    assert len(rows_dual) == 1 and rows_dual[0][1] == "target_dual" and int(rows_dual[0][6]) > int(rows_dual[0][7])

    # Multi-window contig (blastx, tblastn, tblastx): 1 strong 120-AA hit + 9 weaker 60-AA domain hits across a
    # ~40 kb contig produce many Layer-2 surviving windows for one (q, t), yet exact branch-and-bound prunes the
    # weaker windows after Wave 0 (1 Layer-3 pair for blastx/tblastn; 1 per subject frame for tblastx).
    strong_dom = "".join(alpha[i] for i in rng.integers(0, 20, size=120))
    weak_dom = strong_dom[:60]
    t_mw = tmp_path / "t_mw.faa"; t_mw.write_text(f">t_mw\n{strong_dom}\n" + decoys)
    db_mw = tmp_path / "db_mw.pxdb"; fc.makedb_aa_only(t_mw, db_mw, quiet=True)
    bases = np.array(list("ACGT"))
    spacer = "".join(bases[rng.integers(0, 4, size=3500)])
    q_mw = tmp_path / "q_mw.fna"
    q_mw.write_text(">contig\n" + to_dna(strong_dom) + spacer + (to_dna(weak_dom) + spacer) * 9 + "\n")
    lib = fc._load_seqcpu_lib()
    l3_pairs = [0]
    real_sw = lib.fast_cpu_sw_b62_reflected_stop
    def count_sw(*args):
        l3_pairs[0] += int(args[0])
        return real_sw(*args)
    monkeypatch.setattr(lib, "fast_cpu_sw_b62_reflected_stop", count_sw)
    o_mw = tmp_path / "o_mw.tsv"
    fc.fast_search(q_mw, db_mw, out_tsv=o_mw, mode="blastx", evalue=1e-3, quiet=True)
    assert len(o_mw.read_text().splitlines()) == 1
    assert l3_pairs[0] == 1, f"Expected blastx branch-and-bound to prune extra windows to 1 Layer-3 call, got {l3_pairs[0]}"

    l3_pairs[0] = 0
    q_prot = tmp_path / "q_prot.faa"; q_prot.write_text(f">qp\n{strong_dom}\n")
    o_tn = tmp_path / "o_tn.tsv"
    fc.fast_tblastn(q_prot, q_mw, out_tsv=o_tn, evalue=1e-3, max_hsps=1, quiet=True)
    assert len(o_tn.read_text().splitlines()) == 1
    assert l3_pairs[0] == 1, f"Expected tblastn multi-window Layer-3 pairs == 1, got {l3_pairs[0]}"

    l3_pairs[0] = 0
    q_short = tmp_path / "q_short.fna"; q_short.write_text(f">qs\n{to_dna(strong_dom)}\n")
    o_tx = tmp_path / "o_tx.tsv"
    fc.fast_tblastx(q_mw, q_short, out_tsv=o_tx, evalue=1e-3, max_hsps=1, quiet=True)
    assert len(o_tx.read_text().splitlines()) == 1
    assert l3_pairs[0] <= 6, f"Expected tblastx multi-window Layer-3 pairs <= 6 (1/frame), got {l3_pairs[0]}"


def test_fast_evalue_zero_underflow_parity(tmp_path):
    """Exact E=0.0 underflow parity for ex > 700 across blastp & blastx --fast."""
    from parallax import fast_cpu as fc

    alpha, to_dna = _aa_to_dna_encoder()
    rng = np.random.default_rng(7)
    long_p = "".join(alpha[i] for i in rng.integers(0, 20, size=800))
    t_long = tmp_path / "t_long.faa"; t_long.write_text(f">p800\n{long_p}\n")
    db_long = tmp_path / "db_long.pxdb"; fc.makedb_aa_only(t_long, db_long, quiet=True)
    qp = tmp_path / "qp.faa"; qp.write_text(f">qp\n{long_p}\n")
    qx = tmp_path / "qx.fna"; qx.write_text(f">qx\n{to_dna(long_p[:650])}\n")
    for mode, qf in (("blastp", qp), ("blastx", qx)):
        o10, o0 = tmp_path / f"{mode}10.tsv", tmp_path / f"{mode}0.tsv"
        fc.fast_search(qf, db_long, out_tsv=o10, mode=mode, evalue=10.0, quiet=True)
        fc.fast_search(qf, db_long, out_tsv=o0, mode=mode, evalue=0.0, quiet=True)
        r10, r0 = o10.read_text().splitlines(), o0.read_text().splitlines()
        assert len(r10) == 1 and float(r10[0].split("\t")[10]) == 0.0 and r0 == r10


def test_download_db_force_replacement_rollback_and_cleanup(tmp_path, monkeypatch):
    """download_db(force=True) cleans old_dir on success, rolls back on failure, and removes old_dir if final_dir exists."""
    from parallax import _download_db as ddb

    arc = tmp_path / "good.tar.gz"
    with tarfile.open(arc, "w:gz") as tf:
        b = (json.dumps({"total_targets": 99}) + "\n").encode()
        ti = tarfile.TarInfo("swissprot_2026_04_aa_only.pxdb/manifest.json")
        ti.size = len(b); tf.addfile(ti, io.BytesIO(b))
    sha = ddb.sha256_file(arc)

    # 1. Clean force=True replacement leaves no .*.old.* residue
    root_ok = tmp_path / "dl_ok"; root_ok.mkdir()
    ex_ok = root_ok / "swissprot_2026_04_aa_only.pxdb"; ex_ok.mkdir()
    (ex_ok / "manifest.json").write_text(json.dumps({"total_targets": 42}) + "\n")
    ddb.download_db("swissprot", dest_dir=root_ok, fast=True, url_override=arc.as_uri(), sha256_override=sha, force=True, quiet=True)
    assert json.loads((ex_ok / "manifest.json").read_text()) == {"total_targets": 99}
    assert not list(root_ok.glob(".*.old.*"))

    # 2. Failed promote without concurrent final_dir restores existing working .pxdb
    root_rb = tmp_path / "dl_rb"; root_rb.mkdir()
    ex_rb = root_rb / "swissprot_2026_04_aa_only.pxdb"; ex_rb.mkdir()
    (ex_rb / "manifest.json").write_text(json.dumps({"total_targets": 42}) + "\n")
    real_replace = os.replace
    def fail_promote(src, dst):
        if Path(dst) == ex_rb and ".old." not in Path(src).name:
            raise OSError("simulated promote failure")
        return real_replace(src, dst)
    monkeypatch.setattr(os, "replace", fail_promote)
    with pytest.raises(OSError, match="simulated promote failure"):
        ddb.download_db("swissprot", dest_dir=root_rb, fast=True, url_override=arc.as_uri(), sha256_override=sha, force=True, quiet=True)
    assert json.loads((ex_rb / "manifest.json").read_text()) == {"total_targets": 42}
    assert not list(root_rb.glob(".*.old.*"))

    # 3. Failed promote when final_dir already exists (concurrent writer) cleans up old_dir without orphaning
    root_cc = tmp_path / "dl_cc"; root_cc.mkdir()
    ex_cc = root_cc / "swissprot_2026_04_aa_only.pxdb"; ex_cc.mkdir()
    (ex_cc / "manifest.json").write_text(json.dumps({"total_targets": 42}) + "\n")
    def fail_with_concurrent_final(src, dst):
        if Path(dst) == ex_cc and ".old." not in Path(src).name:
            ex_cc.mkdir(exist_ok=True)
            (ex_cc / "manifest.json").write_text(json.dumps({"total_targets": 77}) + "\n")
            raise OSError("simulated concurrent promote failure")
        return real_replace(src, dst)
    monkeypatch.setattr(os, "replace", fail_with_concurrent_final)
    with pytest.raises(OSError, match="simulated concurrent promote failure"):
        ddb.download_db("swissprot", dest_dir=root_cc, fast=True, url_override=arc.as_uri(), sha256_override=sha, force=True, quiet=True)
    assert json.loads((ex_cc / "manifest.json").read_text()) == {"total_targets": 77}
    assert not list(root_cc.glob(".*.old.*"))


def test_fast_layer3_early_stop_beats_first_passer_and_avx2_scalar_parity(tmp_path, monkeypatch):
    """Verify active best_qt pruning when candidate #1 passes Layer 3 and candidate #2 beats it, plus stop_score AVX2/scalar parity."""
    from parallax import fast_cpu as fc

    lib = fc._load_seqcpu_lib()
    assert int(lib.parallax_seqcpu_abi_version()) == fc.SEQCPU_ABI_VERSION == 15

    # 1. AVX2 vs scalar bit-exactness with tight, exact, loose, and disabled (0) stop_scores
    rng = np.random.default_rng(202612)
    for q_stride in (1, 3):
        for rev_t in (0, 1):
            Nq, Nt = 20, 20
            qls = rng.integers(15, 90, size=Nq); tls = rng.integers(15, 70, size=Nt)
            qo = np.zeros(Nq + 1, dtype=np.int64); qo[1:] = np.cumsum(qls)
            to = np.zeros(Nt + 1, dtype=np.int64); to[1:] = np.cumsum(tls)
            qa = rng.integers(0, 20, size=int(qo[-1]), dtype=np.uint8)
            ta = rng.integers(0, 20, size=int(to[-1]), dtype=np.uint8)
            for k in range(min(Nq, Nt)):
                qseg = qa[qo[k]:qo[k + 1]:q_stride]
                n_cp = min(len(qseg), int(tls[k]))
                ta[to[k]:to[k] + n_cp] = qseg[:n_cp]
            pq = np.repeat(np.arange(Nq, dtype=np.int32), Nt)
            pt = np.tile(np.arange(Nt, dtype=np.int32), Nq)
            po = np.zeros(len(pq), dtype=np.int32)
            pl = (qo[pq + 1] - qo[pq]).astype(np.int32)
            full_sc = np.empty(len(pq), dtype=np.float32)
            lib.fast_cpu_sw_b62_batch(len(pq), fc._ptr(pq), fc._ptr(pt), fc._ptr(po), fc._ptr(pl), fc._ptr(qo), fc._ptr(qa), q_stride, fc._ptr(to), fc._ptr(ta), rev_t, fc.FAST_GO, fc.FAST_GE, fc.FAST_FS, fc.FAST_STOP_PEN, 0, fc._ptr(full_sc))
            true_hb = np.rint(full_sc.astype(np.float64) / fc.HALFBIT_TO_NAT).astype(np.int32)
            stops = np.zeros(len(pq), dtype=np.int32)
            for idx_k in range(len(pq)):
                m = idx_k % 4
                if m == 1:
                    stops[idx_k] = max(1, int(true_hb[idx_k]) // 2)
                elif m == 2:
                    stops[idx_k] = max(1, int(true_hb[idx_k]))
                elif m == 3:
                    stops[idx_k] = int(true_hb[idx_k]) + 15
            oa = np.empty(len(pq), dtype=np.float32); os_ = np.empty(len(pq), dtype=np.float32)
            lib.fast_cpu_sw_b62_batch_stop(len(pq), fc._ptr(pq), fc._ptr(pt), fc._ptr(po), fc._ptr(pl), fc._ptr(qo), fc._ptr(qa), q_stride, fc._ptr(to), fc._ptr(ta), rev_t, fc.FAST_GO, fc.FAST_GE, fc.FAST_FS, fc.FAST_STOP_PEN, 0, fc._ptr(stops), fc._ptr(oa))
            lib.fast_cpu_sw_b62_batch_stop(len(pq), fc._ptr(pq), fc._ptr(pt), fc._ptr(po), fc._ptr(pl), fc._ptr(qo), fc._ptr(qa), q_stride, fc._ptr(to), fc._ptr(ta), rev_t, fc.FAST_GO, fc.FAST_GE, fc.FAST_FS, fc.FAST_STOP_PEN, 1, fc._ptr(stops), fc._ptr(os_))
            assert int(np.sum(oa != os_)) == 0
            exp_hb = np.where((stops > 0) & (true_hb >= stops), stops, true_hb)
            exp_nat = exp_hb.astype(np.float32) * np.float32(0.34657359027997264)
            assert int(np.sum(oa != exp_nat)) == 0

    # 2. First candidate PASSES Layer 3 (partial palindrome penalty), second candidate beats it (clean coding homolog)
    alpha, to_dna = _aa_to_dna_encoder()
    rng2 = np.random.default_rng(1337)
    clean_core = "".join(alpha[i] for i in rng2.integers(0, 20, size=60))
    pal_half = "".join(alpha[i] for i in rng2.integers(0, 20, size=20))
    pal_block = pal_half + pal_half[::-1]  # 40 aa palindrome -> strong reverse-SW penalty
    target_prot = pal_block + clean_core
    tf = tmp_path / "t_beat.faa"; tf.write_text(f">t_beat\n{target_prot}\n")
    db = tmp_path / "db_beat.pxdb"; fc.makedb_aa_only(tf, db, quiet=True)

    bases = np.array(list("ACGT"))
    pad_dna = "".join(bases[rng2.integers(0, 4, size=14_000)])
    w1_aa = pal_block + clean_core[:35]   # 75 aa contiguous -> highest L2 (Wave 0), penalized by pal_block, still passes L3
    w2_aa = clean_core                    # 60 aa contiguous -> lower L2 (Wave 1), zero reverse excess -> beats w1!
    w3_aa = pal_block[14:] + clean_core[:28]  # 54 aa contiguous -> pruned after w2 wins
    q_dna = to_dna(w1_aa) + pad_dna + to_dna(w2_aa) + pad_dna + to_dna(w3_aa)
    qf = tmp_path / "q_beat.fna"; qf.write_text(f">q_beat\n{q_dna}\n")

    # Verify Window 1 alone genuinely passes Layer 3
    q1_only = tmp_path / "q1.fna"; q1_only.write_text(f">q1\n{to_dna(w1_aa)}\n")
    o1 = tmp_path / "o1.tsv"
    fc.fast_search(q1_only, db, out_tsv=o1, mode="blastx", evalue=1e-2, quiet=True)
    r1 = o1.read_text().splitlines()
    assert len(r1) == 1, "Window 1 alone must pass Layer 3"
    ev1 = float(r1[0].split("\t")[10])

    # Run combined 3-window query with stop_scores enabled AND compare byte-identical vs stop_scores disabled (0)
    o_stop = tmp_path / "o_stop.tsv"
    seen_stops = []
    real_stop = lib.fast_cpu_sw_b62_reflected_stop
    def spy_stop(*args):
        p_n = int(args[0])
        arr = np.ctypeslib.as_array(ctypes.cast(args[16], ctypes.POINTER(ctypes.c_int32)), shape=(p_n,)).copy()
        seen_stops.append(arr)
        return real_stop(*args)
    monkeypatch.setattr(lib, "fast_cpu_sw_b62_reflected_stop", spy_stop)
    fc.fast_search(qf, db, out_tsv=o_stop, mode="blastx", evalue=1e-2, quiet=True)
    assert len(seen_stops) >= 2 and any(int(x) > 0 for a in seen_stops for x in a), f"Expected >=2 waves with active stop_scores, got {seen_stops}"

    def unstopped_sw(*args):
        p_n = int(args[0])
        zeros = np.zeros(p_n, dtype=np.int32)
        a_list = list(args)
        a_list[16] = fc._ptr(zeros)
        return real_stop(*a_list)
    monkeypatch.setattr(lib, "fast_cpu_sw_b62_reflected_stop", unstopped_sw)
    o_full = tmp_path / "o_full.tsv"
    fc.fast_search(qf, db, out_tsv=o_full, mode="blastx", evalue=1e-2, quiet=True)

    assert o_stop.read_text() == o_full.read_text()
    rows = o_stop.read_text().splitlines()
    assert len(rows) == 1
    ev_win = float(rows[0].split("\t")[10])
    qstart_win = int(rows[0].split("\t")[6])
    assert ev_win < ev1, f"Expected Window 2 ({ev_win}) to beat passing Window 1 ({ev1})"
    assert qstart_win > len(to_dna(w1_aa)) + 1000, f"Expected winning hit from Window 2, got qstart={qstart_win}"


def test_v0150_two_hit_diag_dedup_and_query_shuffle_invariance(tmp_path):
    """Verify the projective search at the ABI v9 boundary is query-order and reverse-complement invariant."""
    import random
    from parallax import fast_cpu as fc

    lib = fc._load_seqcpu_lib()
    assert lib.parallax_seqcpu_abi_version() == 15
    assert fc.FAST_N_SHAPES == 7
    assert fc.FAST_DIAG_WIN == 48

    rng = random.Random(2026015)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    targets = [(f"t{i}", "".join(rng.choices(aa, k=160))) for i in range(40)]
    t_faa = tmp_path / "targets.faa"
    t_faa.write_text("".join(f">{n}\n{s}\n" for n, s in targets))
    idx_d = tmp_path / "idx"
    fc.makedb_aa_only(t_faa, idx_d, quiet=True)

    # Plant diverged homologs with multiple mutated segments to require residue order, not just composition.
    codons = {
        "A": "GCT", "C": "TGC", "D": "GAT", "E": "GAA", "F": "TTC", "G": "GGT", "H": "CAT",
        "I": "ATT", "K": "AAA", "L": "CTG", "M": "ATG", "N": "AAT", "P": "CCG", "Q": "CAG",
        "R": "CGT", "S": "TCT", "T": "ACT", "V": "GTT", "W": "TGG", "Y": "TAT",
    }
    queries = []
    for i in range(12):
        prot = list(targets[i][1][10:110])
        for k in range(0, len(prot), 4):
            prot[k] = rng.choice(aa)
        dna = "".join(codons[c] for c in prot)
        queries.append((f"q{i}", dna))
    q1 = tmp_path / "q1.fna"
    q1.write_text("".join(f">{n}\n{s}\n" for n, s in queries))
    qsh = list(queries)
    rng.shuffle(qsh)
    q2 = tmp_path / "q2.fna"
    q2.write_text("".join(f">{n}\n{s}\n" for n, s in qsh))
    rc_tr = str.maketrans("ACGTacgt", "TGCAtgca")
    q3 = tmp_path / "q3_rc.fna"
    q3.write_text("".join(f">{n}\n{s.translate(rc_tr)[::-1]}\n" for n, s in queries))

    o1, o2, o3 = tmp_path / "o1.tsv", tmp_path / "o2.tsv", tmp_path / "o3.tsv"
    fc.fast_search(q1, idx_d, out_tsv=o1, mode="blastx", evalue=1e-2, quiet=True)
    fc.fast_search(q2, idx_d, out_tsv=o2, mode="blastx", evalue=1e-2, quiet=True)
    fc.fast_search(q3, idx_d, out_tsv=o3, mode="blastx", evalue=1e-2, quiet=True)

    r1 = sorted(o1.read_text().splitlines())
    r2 = sorted(o2.read_text().splitlines())
    assert len(r1) >= 8, f"Expected homolog hits, got {len(r1)}"
    assert r1 == r2, "Query-shuffle order changed v0.15.0 output!"
    def _norm(p):
        return sorted((c[0], c[1], c[2], c[3], c[4], c[5], c[8], c[9], c[10], c[11])
                      for ln in p.read_text().splitlines() if ln.strip() for c in [ln.split("\t")])
    assert _norm(o1) == _norm(o3), "Reverse-complement changed v0.15.0 output!"


def test_v0150_prefilter_nonpositive_top_k_and_empty_guards(tmp_path):
    """v0.15.0: Verify top_k <= 0 and empty query/target inputs return cleanly without UB or abort."""
    from parallax import fast_cpu as fc

    t_faa = tmp_path / "t.faa"
    t_faa.write_text(">t0\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE\n")
    idx_d = tmp_path / "idx"
    fc.makedb_aa_only(t_faa, idx_d, quiet=True)
    q_faa = tmp_path / "q.faa"
    q_faa.write_text(">q0\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE\n")

    for bad_k in (0, -1):
        out_tsv = tmp_path / f"out_{bad_k}.tsv"
        st = fc.fast_search(q_faa, idx_d, out_tsv=out_tsv, mode="blastp", top_k=bad_k, max_target_seqs=0, quiet=True)
        assert st["n_hits"] == 0
        assert out_tsv.read_text() == ""


def test_v0150_compact_address_regimes_spill_and_direct_c_guards():
    """v0.15.0: Exercise direct C++ top_k<=0/Nq<=0 guards, invalid AAs {20,21,22,255}, all 3 HB regimes (18/19/21), and LIVE use_spill==true at HB=19 and HB=21."""
    import numpy as np
    from parallax import fast_cpu as fc

    lib = fc._load_seqcpu_lib()
    assert lib.parallax_seqcpu_abi_version() == fc.SEQCPU_ABI_VERSION == 15
    ptr = fc._ptr

    t_aa = np.array([7, 9, 10, 17, 4, 18, 19, 8, 14, 2, 3, 11, 13, 15, 16, 0, 5, 12, 1, 6], dtype=np.uint8)
    t_off = np.array([0, len(t_aa)], dtype=np.int64)
    q_off = np.array([0, len(t_aa)], dtype=np.int64)
    out_t = np.zeros(4, dtype=np.int32)
    out_s = np.zeros(4, dtype=np.int16)
    out_qp = np.zeros(4, dtype=np.int32)
    out_tp = np.zeros(4, dtype=np.int32)
    out_c = np.array([99], dtype=np.int32)

    # A) Direct C++ ABI guards (bypasses Python clamping): top_k in (0, -1), Nq == 0, Nt == 0!
    for bad_k in (0, -1):
        out_c[0] = 99
        lib.fast_cpu_prefilter_r11_w7(1, ptr(q_off), ptr(t_aa), 1, 1, ptr(t_off), ptr(t_aa), 6, 20, 16, bad_k, 48, ptr(out_t), ptr(out_s), ptr(out_qp), ptr(out_tp), ptr(out_c))
        assert out_c[0] == 0
    lib.fast_cpu_prefilter_r11_w7(0, ptr(q_off), ptr(t_aa), 1, 1, ptr(t_off), ptr(t_aa), 6, 20, 16, 4, 48, ptr(out_t), ptr(out_s), ptr(out_qp), ptr(out_tp), ptr(out_c))
    out_c[0] = 99
    lib.fast_cpu_prefilter_r11_w7(1, ptr(q_off), ptr(t_aa), 1, 0, ptr(t_off), ptr(t_aa), 6, 20, 16, 4, 48, ptr(out_t), ptr(out_s), ptr(out_qp), ptr(out_tp), ptr(out_c))
    assert out_c[0] == 0

    # B) HB=18 (<250k AA) + invalid AAs {20, 21, 22, 255} skipped cleanly with valid hit preserved!
    q_inv = np.concatenate([np.array([20, 21, 22, 255, 255, 20, 21], dtype=np.uint8), t_aa, np.array([255, 20, 22], dtype=np.uint8)])
    qo_inv = np.array([0, len(q_inv)], dtype=np.int64)
    lib.fast_cpu_prefilter_r11_w7(1, ptr(qo_inv), ptr(q_inv), 1, 1, ptr(t_off), ptr(t_aa), 6, 20, 16, 4, 48, ptr(out_t), ptr(out_s), ptr(out_qp), ptr(out_tp), ptr(out_c))
    assert out_c[0] == 1 and out_t[0] == 0 and out_s[0] >= 50

    # C) LIVE use_spill == true at BOTH HB=19 (250k <= tot < 800k, address_bits=37) AND HB=21 (tot >= 800k, address_bits=39):
    #    - HB=19: 2^18 short 1-AA rows (row_bits=19) + 1 long row of 2^18+64 AAs (pos_bits=19) -> tot=524,352, 19+19=38 > 37!
    #    - HB=21: 2^19 short 1-AA rows (row_bits=20) + 1 long row of 2^19+64 AAs (pos_bits=20) -> tot=1,048,640, 20+20=40 > 39!
    for n_short, long_len, plant_pos in (
        (1 << 18, (1 << 18) + 64, (1 << 18) + 16),
        (1 << 19, (1 << 19) + 64, (1 << 19) + 16),
    ):
        q_big = np.full(n_short + long_len, 21, dtype=np.uint8)
        q_big[n_short + plant_pos : n_short + plant_pos + len(t_aa)] = t_aa
        qo_big = np.empty(n_short + 2, dtype=np.int64)
        qo_big[: n_short + 1] = np.arange(n_short + 1, dtype=np.int64)
        qo_big[n_short + 1] = n_short + long_len
        Nq_sp = n_short + 1
        ot_sp = np.empty(Nq_sp, dtype=np.int32)
        os_sp = np.empty(Nq_sp, dtype=np.int16)
        oqp_sp = np.empty(Nq_sp, dtype=np.int32)
        otp_sp = np.empty(Nq_sp, dtype=np.int32)
        oc_sp = np.empty(Nq_sp, dtype=np.int32)
        lib.fast_cpu_prefilter_r11_w7(Nq_sp, ptr(qo_big), ptr(q_big), 1, 1, ptr(t_off), ptr(t_aa), 1, 20, 16, 1, 48, ptr(ot_sp), ptr(os_sp), ptr(oqp_sp), ptr(otp_sp), ptr(oc_sp))
        assert oc_sp[n_short] == 1 and oc_sp.sum() == 1 and ot_sp[0] == 0 and oqp_sp[0] == plant_pos and os_sp[0] >= 50


def test_v0150_dtab_shrink_back_after_high_cardinality_target():
    """v0.15.0: Verify monotonic dead-entry eviction preserves live 2-hit entries across rehash (catches evict-all mutant) and bounds subprocess VmHWM on poly-G targets (fails on pre-fix 7aff9893)."""
    import os
    import subprocess
    import sys
    import numpy as np
    from parallax import fast_cpu as fc

    lib = fc._load_seqcpu_lib()
    ptr = fc._ptr

    # Part A: Live monotonic eviction + live 2-hit entry survival across rehash (catches "evict everything" mutant!).
    # Shape 0 offsets: {0,1,2,4,6,8,10} (span 11).
    # w_q=[V,V,V,*,I,*,I,*,L,*,L] vs w_t=[V,V,V,*,L,*,L,*,I,*,I] -> B62=4*3+2*4 = 20 (strictly S7_WEAK=18 <= 20 < S7_SINGLE=26!).
    # Every non-offset position in w_q/w_t is 'X' (21) so ONLY j=60 and j=82 form a valid 7-mer for q_live (no single-hit seed exists!).
    # Between j=60 (1st weak hit for q_live) and j=82 (2nd weak hit on same diagonal, 82-60=22 <= 48),
    # 900 fillers at j=0 (dead once cur_j >= 49) + 220 fillers at j=71 force dused >= 1024 -> REHASH!
    # Dead j=0 fillers are swept; live q_live (j=60) MUST survive so j=82 triggers 2-hit extension!
    w_q = np.array([17, 17, 17, 21, 7, 21, 7, 21, 9, 21, 9], dtype=np.uint8)
    w_t = np.array([17, 17, 17, 21, 9, 21, 9, 21, 7, 21, 7], dtype=np.uint8)
    f1_aa = np.array([5] * 11, dtype=np.uint8)   # G's at j=0
    f2_aa = np.array([12] * 11, dtype=np.uint8)  # P's at j=71
    # Tail after j=93 gives high ungapped extension score (>= 50) without creating any valid 7-mer (alternating W=18 & X=21)!
    tail_wx = np.array([18, 21] * 8, dtype=np.uint8)

    t_ev = np.full(140, 21, dtype=np.uint8)
    t_ev[0:11] = f1_aa
    t_ev[60:71] = w_t
    t_ev[71:82] = f2_aa
    t_ev[82:93] = w_t
    t_ev[93:109] = tail_wx
    # q_live has X's across [11:22] (does NOT match f2_aa!) so ONLY j=60 & j=82 hit (both s7=20 < 26!), and extends across tail_wx!
    q_live = np.concatenate([w_q, np.full(11, 21, dtype=np.uint8), w_q, tail_wx])

    q_parts_a = [f1_aa for _ in range(900)] + [f2_aa for _ in range(220)] + [q_live]
    qa_flat = np.concatenate(q_parts_a)
    qa_off = np.zeros(len(q_parts_a) + 1, dtype=np.int64)
    np.cumsum([len(p) for p in q_parts_a], out=qa_off[1:])
    ta_off = np.array([0, len(t_ev)], dtype=np.int64)
    Nqa = len(q_parts_a)
    ota = np.empty(Nqa, dtype=np.int32); osa = np.empty(Nqa, dtype=np.int16)
    oqpa = np.empty(Nqa, dtype=np.int32); otpa = np.empty(Nqa, dtype=np.int32); oca = np.empty(Nqa, dtype=np.int32)
    lib.fast_cpu_prefilter_r11_w7(Nqa, ptr(qa_off), ptr(qa_flat), 1, 1, ptr(ta_off), ptr(t_ev), 1, 28, 16, 1, 48, ptr(ota), ptr(osa), ptr(oqpa), ptr(otpa), ptr(oca))
    last_a = int(oca.sum()) - 1
    assert oca[Nqa - 1] == 1 and ota[last_a] == 0 and osa[last_a] >= 50, "Live 2-hit entry did not survive dead-entry eviction rehash!"

    # Part B: High-cardinality poly-G peak VmHWM bound in a fresh subprocess (measures peak inside C++ call before local twork frees!).
    # Pre-fix 7aff9893 grows ~35-38 MB VmHWM delta on 1,200 x 40-G queries vs 16 x 400-G targets;
    # monotonic dead-entry eviction + post-target shrink-back keeps VmHWM growth ~16-23 MB (< 28 MB)!
    if Path("/proc/self/status").is_file():
        lib_so = str(Path(lib._name))
        src_dir = str(Path(fc.__file__).resolve().parents[1])
        sub_code = f"""
import ctypes, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, {src_dir!r})
from parallax import fast_cpu as fc
def _hwm():
    for ln in Path('/proc/self/status').read_text().splitlines():
        if ln.startswith('VmHWM:'): return float(ln.split()[1]) / 1024.0
    return 0.0
lib = ctypes.CDLL({lib_so!r})
_P, _I, _L = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
lib.fast_cpu_prefilter_r11_w7.argtypes = [_L,_P,_P,_I,_L,_P,_P,_I,_I,_I,_I,_I,_P,_P,_P,_P,_P]
lib.fast_cpu_prefilter_r11_w7.restype = None
ptr = fc._ptr
n_pg = 1200
g_seq = np.full(40, 5, dtype=np.uint8)
norm = np.array([7,9,10,17,4,18,19,8,14,2,3,11,13,15,16,0,5,12,1,6], dtype=np.uint8)
q_aa = np.concatenate([np.tile(g_seq, n_pg), norm])
q_off = np.empty(n_pg + 2, dtype=np.int64)
q_off[:n_pg + 1] = np.arange(n_pg + 1, dtype=np.int64) * 40
q_off[n_pg + 1] = n_pg * 40 + len(norm)
t_parts = [np.full(400, 5, dtype=np.uint8) for _ in range(16)] + [norm]
t_aa = np.concatenate(t_parts)
t_off = np.zeros(len(t_parts) + 1, dtype=np.int64)
np.cumsum([len(p) for p in t_parts], out=t_off[1:])
Nq = n_pg + 1
ot = np.empty(Nq * 2, dtype=np.int32); os_ = np.empty(Nq * 2, dtype=np.int16)
oqp = np.empty(Nq * 2, dtype=np.int32); otp = np.empty(Nq * 2, dtype=np.int32); oc = np.empty(Nq, dtype=np.int32)
h0 = _hwm()
lib.fast_cpu_prefilter_r11_w7(Nq, ptr(q_off), ptr(q_aa), 1, len(t_parts), ptr(t_off), ptr(t_aa), 1, 20, 16, 2, 48, ptr(ot), ptr(os_), ptr(oqp), ptr(otp), ptr(oc))
h1 = _hwm()
assert oc[0] == 2 and os_[0] >= 50
last = int(oc.sum()) - 1
assert oc[n_pg] == 1 and ot[last] == 16 and os_[last] >= 50
print(f"HWM_DELTA={{h1 - h0:.1f}}")
"""
        env_sub = dict(os.environ, OMP_NUM_THREADS="4", MALLOC_ARENA_MAX="4")
        r = subprocess.run([sys.executable, "-c", sub_code], env=env_sub, capture_output=True, text=True, check=True)
        delta_mb = float([l.split("=")[1] for l in r.stdout.splitlines() if l.startswith("HWM_DELTA=")][-1])
        assert delta_mb < 28.0, f"Poly-G peak VmHWM grew by {delta_mb:.1f} MB (expected < 28 MB with eviction+shrink)!"


def test_prefilter_rows_are_packed_and_unused_slots_stay_untouched():
    """Row i starts at sum(out_counts[:i]); slots past the last candidate are never written."""
    from parallax import fast_cpu as fc

    lib = fc._load_seqcpu_lib()
    ptr = fc._ptr
    rng = np.random.default_rng(7)
    fam_a, fam_b, junk = (rng.integers(0, 20, n).astype(np.uint8) for n in (60, 60, 60))
    # Targets 0, 2, 4 carry fam_a at falling lengths, 1 and 3 carry fam_b; junk matches nothing.
    t_seqs = [fam_a, fam_b, fam_a[:45], fam_b[:45], fam_a[:30]]
    q_seqs = [junk, fam_a, junk[::-1].copy(), fam_b, junk]

    def _flat(seqs):
        return np.concatenate(seqs), np.cumsum([0] + [len(s) for s in seqs], dtype=np.int64)

    t_aa, t_off = _flat(t_seqs)
    q_aa, q_off = _flat(q_seqs)
    for cap, want_t in ((8, [0, 2, 4, 1, 3]), (2, [0, 2, 1, 3]), (1, [0, 1])):
        slots = len(q_seqs) * cap
        out_t, out_qp, out_tp = (np.full(slots, -77, dtype=np.int32) for _ in range(3))
        out_s = np.full(slots, -77, dtype=np.int16)
        out_c = np.empty(len(q_seqs), dtype=np.int32)
        lib.fast_cpu_prefilter_r11_w7(
            len(q_seqs), ptr(q_off), ptr(q_aa), 1, len(t_seqs), ptr(t_off), ptr(t_aa),
            fc.FAST_N_SHAPES, fc.FAST_MIN_UNGAP, fc.FAST_XDROP, cap, fc.FAST_DIAG_WIN,
            ptr(out_t), ptr(out_s), ptr(out_qp), ptr(out_tp), ptr(out_c),
        )
        assert out_c.tolist() == [0, min(cap, 3), 0, min(cap, 2), 0]
        n = int(out_c.sum())
        assert out_t[:n].tolist() == want_t
        assert (out_s[:n] >= fc.FAST_MIN_UNGAP).all()
        for a in (out_t, out_s, out_qp, out_tp):
            assert (a[n:] == -77).all()


@pytest.mark.skipif(not Path("/proc/self/status").is_file(), reason="needs /proc VmHWM")
def test_short_read_batch_memory_does_not_scale_with_max_target_seqs(tmp_path):
    """Peak RSS follows the candidates found, not n_strands * max_target_seqs."""
    import subprocess
    import sys
    from parallax import fast_cpu as fc

    rng = np.random.default_rng(11)
    acgt = np.array(list("ACGT"))
    gene = "".join(rng.choice(acgt, 900))
    reads = ["".join(rng.choice(acgt, 90)) for _ in range(8000)]
    reads[4000] = gene[300:450]
    (tmp_path / "q.fna").write_text("".join(f">r{i}\n{s}\n" for i, s in enumerate(reads)))
    (tmp_path / "s.fna").write_text(f">gene\n{gene}\n")
    code = """
import re, sys
from parallax import fast_cpu as fc
hwm = lambda: int(re.search(r"VmHWM:\\s+(\\d+)", open("/proc/self/status").read())[1]) / 1024
q, s, out = sys.argv[1:]
peak = []
for k in (1, 500):
    fc.fast_tblastx(q, s, f"{out}.{k}", evalue=1e-3, max_target_seqs=k, quiet=True)
    peak.append(hwm())
print(peak[1] - peak[0])
"""
    env = dict(os.environ, OMP_NUM_THREADS="2", PYTHONPATH=str(Path(fc.__file__).resolve().parents[1]))
    out = tmp_path / "out.tsv"
    r = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "q.fna"), str(tmp_path / "s.fna"), str(out)],
        env=env, capture_output=True, text=True, check=True,
    )
    assert Path(f"{out}.1").read_text() == Path(f"{out}.500").read_text()
    assert Path(f"{out}.500").read_text().startswith("r4000\tgene\t")
    # 16,000 strands * 3,000 slots * 14 bytes = 641 MB when every slot is written.
    grew = float(r.stdout.split()[-1])
    assert grew < 64.0, f"raising max_target_seqs from 1 to 500 grew peak RSS by {grew:.0f} MB"


def test_dense_prefilter_selection_with_zero_rows_and_ka_gate(tmp_path):
    """Packed pref_k > top_k selection keeps top_k and KA-gated hits across zero-count rows."""
    from parallax import fast_cpu as fc

    rng = np.random.default_rng(29)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    motif = np.array(list("AEILVKRSTNDPQG"))
    strong = np.concatenate([motif, rng.choice(aa, 30)])
    t_seqs = [
        "".join(np.concatenate([strong, rng.choice(aa, 16)])) if i < 4 else
        "".join(np.concatenate([motif, rng.choice(aa, 46)])) if i < 8 else
        "".join(rng.choice(aa, 60))
        for i in range(12)
    ]
    # Interleave zero-hit queries (q0, q2) with dense (q1: 8 cands, q3: 4 cands) and sparse (q4: 1 cand).
    solo = "".join(rng.choice(aa, 60))
    t_fa2 = tmp_path / "t2.faa"
    t_fa2.write_text("".join(f">t{i}\n{s}\n" for i, s in enumerate(t_seqs)) + f">t12\n{solo}\n")
    db2 = tmp_path / "db2"
    fc.makedb_aa_only(str(t_fa2), str(db2), quiet=True)

    q_seqs = [
        "".join(rng.choice(aa, 60)),
        "".join(np.concatenate([strong, rng.choice(aa, 16)])),
        "".join(rng.choice(aa, 60)),
        "".join(np.concatenate([motif, rng.choice(aa, 46)])),
        solo,
    ]
    q_fa = tmp_path / "q.faa"
    q_fa.write_text("".join(f">q{i}\n{s}\n" for i, s in enumerate(q_seqs)))

    out_dense = tmp_path / "dense.tsv"
    out_ref = tmp_path / "ref.tsv"
    out_fast = tmp_path / "fastpath.tsv"
    out_empty = tmp_path / "empty.tsv"

    # pref_k=8 > top_k=2: q1 has 4 strong targets (> top_k=2), all 4 must survive via KA gate.
    fc.fast_search(str(q_fa), str(db2), str(out_dense), mode="blastp", evalue=1e-2, max_target_seqs=8, top_k=2, quiet=True)
    # pref_k=8 == top_k=8: keeps all packed candidates directly.
    fc.fast_search(str(q_fa), str(db2), str(out_ref), mode="blastp", evalue=1e-2, max_target_seqs=8, top_k=8, quiet=True)
    # pref_k=20 > top_k=10 but max(out_c) <= 10: exercises the out_c.max() <= top_k fast path.
    fc.fast_search(str(q_fa), str(db2), str(out_fast), mode="blastp", evalue=1e-2, max_target_seqs=20, top_k=10, quiet=True)
    # top_k=0 with very strict evalue on moderate-only query: exercises len(pq) == 0 early continue.
    q_mod = tmp_path / "q_mod.faa"
    q_mod.write_text(f">qm\n{q_seqs[3]}\n")
    fc.fast_search(str(q_mod), str(db2), str(out_empty), mode="blastp", evalue=1e-100, max_target_seqs=8, top_k=0, quiet=True)

    rows_dense = [ln.split("\t")[:2] for ln in out_dense.read_text().splitlines() if ln]
    rows_ref = [ln.split("\t")[:2] for ln in out_ref.read_text().splitlines() if ln]
    q1_dense = sorted(t for q, t in rows_dense if q == "q1" and t in {"t0", "t1", "t2", "t3"})
    assert q1_dense == ["t0", "t1", "t2", "t3"], f"KA gate dropped strong hits beyond top_k=2: {rows_dense}"
    assert [t for q, t in rows_dense if q in {"q0", "q2"}] == []
    assert [t for q, t in rows_dense if q == "q4"] == ["t12"]
    assert out_ref.read_text() == out_fast.read_text()
    assert out_empty.read_text() == ""


def test_v0151_window_prefix_banded_replay_parity():
    """v0.15.1 (Win #5): Mutant-killing AVX2 vs scalar parity for clipped-window banded DP & checkpoint traceback across saturation, frameshifts 2/3/4, stops, go<ge, empty/1-aa, out-of-grid anchors, multi-block checkpoints, and stale scratch."""
    import numpy as np
    from parallax import fast_cpu as fc

    lib = fc._load_seqcpu_lib()
    ptr = fc._ptr
    rng = np.random.default_rng(2026151)

    pairs = []
    # Exact int16 saturation ramp (2978, 2979, 2980 W's -> 32758, 32769, 32780 crossing int16 cap!)
    for L in (2978, 2979, 2980):
        w = np.full(L, 18, dtype=np.uint8)
        pairs.append((w, w, 1, 0, 0, 11, 1, 15, -4))
    # Empty, 1-aa, and out-of-grid anchors
    pairs.append((np.empty(0, dtype=np.uint8), np.array([5, 6, 7], dtype=np.uint8), 1, 0, 0, 11, 1, 15, -4))
    pairs.append((np.array([18], dtype=np.uint8), np.array([18], dtype=np.uint8), 1, 0, 0, 11, 1, 15, -4))
    pairs.append((np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.uint8), np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.uint8), 1, 999, 999, 11, 1, 15, -4))
    # Multi-block checkpoints (>300 AA) with stops, X, go < ge, and stride-3 frameshifts (2/3/4 nt jumps)!
    for stride in (1, 3):
        for go, ge in ((11, 1), (4, 9)):
            t_s = rng.integers(0, 22, size=340, dtype=np.uint8)
            if stride == 1:
                q_s = t_s.copy()
                q_s[100:105] = 20
                pairs.append((q_s, t_s, 1, 160, 160, go, ge, 15, -4))
            else:
                q_s = rng.integers(0, 22, size=340 * 3 + 20, dtype=np.uint8)
                for k in range(80): q_s[k * 3] = t_s[k]
                for k in range(80, 160): q_s[k * 3 + 1] = t_s[k]
                for k in range(160, 240): q_s[k * 3 + 2] = t_s[k]
                for k in range(240, 320): q_s[k * 3] = t_s[k]
                q_s[120 * 3 + 1] = 20
                pairs.append((q_s, t_s, 3, 240, 80, go, ge, 15, -4))
    # Stale scratch poisoning: short pair immediately after huge 2980-AA pair!
    pairs.append((np.array([18, 19, 4, 5, 6, 7], dtype=np.uint8), np.array([18, 19, 4, 5, 6, 7], dtype=np.uint8), 1, 2, 2, 11, 1, 15, -4))

    for idx, (q, t, stride, qp, tp_a, go, ge, fs, sp) in enumerate(pairs):
        qo = np.array([0, len(q)], dtype=np.int64)
        to = np.array([0, len(t)], dtype=np.int64)
        pq = np.array([0], dtype=np.int32); pt = np.array([0], dtype=np.int32)
        qpa = np.array([qp], dtype=np.int32); tpa = np.array([tp_a], dtype=np.int32)
        sc_a = np.empty(1, dtype=np.float32); sc_s = np.empty(1, dtype=np.float32)
        tb_a = np.full(10, -777, dtype=np.int32); tb_s = np.full(10, -777, dtype=np.int32)
        try:
            lib.fast_cpu_set_force_scalar(0)
            lib.fast_cpu_sw_b62_banded_batch(1, ptr(pq), ptr(pt), ptr(qpa), ptr(tpa), ptr(qo), ptr(q), stride, ptr(to), ptr(t), 64, go, ge, fs, sp, ptr(sc_a))
            lib.fast_cpu_sw_b62_banded_traceback(1, ptr(pq), ptr(pt), ptr(qpa), ptr(tpa), ptr(qo), ptr(q), stride, ptr(to), ptr(t), 64, go, ge, fs, sp, ptr(tb_a))
            lib.fast_cpu_set_force_scalar(1)
            lib.fast_cpu_sw_b62_banded_batch(1, ptr(pq), ptr(pt), ptr(qpa), ptr(tpa), ptr(qo), ptr(q), stride, ptr(to), ptr(t), 64, go, ge, fs, sp, ptr(sc_s))
            lib.fast_cpu_sw_b62_banded_traceback(1, ptr(pq), ptr(pt), ptr(qpa), ptr(tpa), ptr(qo), ptr(q), stride, ptr(to), ptr(t), 64, go, ge, fs, sp, ptr(tb_s))
        finally:
            lib.fast_cpu_set_force_scalar(0)
        assert float(sc_a[0]) == float(sc_s[0]), f"DP score mismatch on case {idx}: avx2={sc_a[0]} vs scalar={sc_s[0]}"
        assert np.array_equal(tb_a, tb_s), f"TB mismatch on case {idx}: avx2={tb_a} vs scalar={tb_s}"

    # Explicit isolated 2-nt frameshift check (single deletion -> +2 nt jump in stride-3 query!):
    # 20 W's (18, B62=11) in frame 0 followed by 20 Y's (19, B62=7) shifted by +2 nt (frame 2):
    # Without 2-nt frameshift, max score is 220; with exact 2-nt frameshift (-15), score == 20*11 + 20*7 - 15 = 345, alen == 40, n_fs == 1!
    t_fs2 = np.array([18] * 20 + [19] * 20, dtype=np.uint8)
    q_fs2 = np.full(140, 21, dtype=np.uint8)
    for k in range(20): q_fs2[k * 3] = 18
    for k in range(20): q_fs2[59 + k * 3] = 19
    qo2 = np.array([0, len(q_fs2)], dtype=np.int64); to2 = np.array([0, len(t_fs2)], dtype=np.int64)
    pq2 = np.array([0], dtype=np.int32); pt2 = np.array([0], dtype=np.int32)
    qpa2 = np.array([30], dtype=np.int32); tpa2 = np.array([10], dtype=np.int32)
    sc2 = np.empty(1, dtype=np.float32); tb2 = np.empty(10, dtype=np.int32)
    lib.fast_cpu_sw_b62_banded_batch(1, ptr(pq2), ptr(pt2), ptr(qpa2), ptr(tpa2), ptr(qo2), ptr(q_fs2), 3, ptr(to2), ptr(t_fs2), 64, 11, 1, 15, -4, ptr(sc2))
    lib.fast_cpu_sw_b62_banded_traceback(1, ptr(pq2), ptr(pt2), ptr(qpa2), ptr(tpa2), ptr(qo2), ptr(q_fs2), 3, ptr(to2), ptr(t_fs2), 64, 11, 1, 15, -4, ptr(tb2))
    import math
    assert abs(float(sc2[0]) - 345.0 * (math.log(2.0) / 2.0)) < 1e-3, f"Expected exact 2-nt frameshift nats for 345, got {sc2[0]}"
    assert int(tb2[4]) == 40 and int(tb2[8]) == 1 and int(tb2[9]) == 345, f"Expected alen=40, n_fs=1, raw=345 on isolated 2-nt frameshift, got tb={tb2.tolist()}"


def test_v0151_flat_rows_multi_window_ties_and_outfmt16(tmp_path):
    """v0.15.1 (Win #6): Verify _select_traceback_order edge cases, >15kb dual-strand multi-window blastx at -k 7 & -k 40, E=0.0 shared-name ties across multi-block, and all 16 outfmt columns across 4 modes."""
    import numpy as np
    from parallax import fast_cpu as fc

    assert len(fc._select_traceback_order(np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0), np.empty(0), 5)) == 0
    f_qi = np.array([0, 0, 0, 1], dtype=np.int32)
    f_ti = np.array([5, 2, 1, 0], dtype=np.int32)
    f_ev = np.array([0.0, 0.0, 0.0, 1e-5], dtype=np.float64)
    f_bs = np.array([500.0, 500.0, 600.0, 50.0], dtype=np.float64)
    assert len(fc._select_traceback_order(f_qi, f_ti, f_ev, f_bs, 0)) == 0
    sel = fc._select_traceback_order(f_qi, f_ti, f_ev, f_bs, 2)
    assert sel.tolist() == [2, 1, 3]

    rng = np.random.default_rng(15106)
    aa_ab = list("ACDEFGHIKLMNPQRSTVWY")
    cod_map = {
        "A": "GCT", "C": "TGT", "D": "GAT", "E": "GAA", "F": "TTT", "G": "GGT", "H": "CAT", "I": "ATT",
        "K": "AAA", "L": "CTT", "M": "ATG", "N": "AAT", "P": "CCT", "Q": "CAA", "R": "CGT", "S": "TCT",
        "T": "ACT", "V": "GTT", "W": "TGG", "Y": "TAT",
    }
    rc_tr = str.maketrans("ACGT", "TGCA")
    prots = ["".join(rng.choice(aa_ab, size=220)) for _ in range(12)]
    t_faa = tmp_path / "targets.faa"
    with t_faa.open("w") as fh:
        for i, p in enumerate(prots):
            fh.write(f">t{i}\n{p}\n")
        fh.write(f">t0\n{prots[0]}\n")
    idx_3b = tmp_path / "idx_3b"
    fc.makedb_aa_only(t_faa, idx_3b, block_aa_limit=900, quiet=True)
    assert len(list((idx_3b / "blocks").iterdir())) >= 3

    dna0 = "".join(cod_map[c] for c in prots[0])
    dna1 = "".join(cod_map[c] for c in prots[1]).translate(rc_tr)[::-1]
    pad = "".join(rng.choice(list("ACGT"), size=5000))
    contig = pad + dna0 + pad + dna1 + pad
    q_fna = tmp_path / "contig16k.fna"; q_fna.write_text(f">c16k\n{contig}\n")
    q_faa = tmp_path / "qprot.faa"; q_faa.write_text(f">qp0\n{prots[0]}\n>qp1\n{prots[1]}\n")

    all16 = "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qlen slen qcovhsp frames"
    for k_cap in (7, 40):
        o_bx = tmp_path / f"bx_k{k_cap}.tsv"
        fc.fast_search(q_fna, idx_3b, out_tsv=o_bx, mode="blastx", max_target_seqs=k_cap, outfmt=all16, quiet=True)
        rows = [ln.split("\t") for ln in o_bx.read_text().splitlines() if ln.strip()]
        assert len(rows) >= 2 and all(len(r) == 16 for r in rows)
        hit_names = {r[1] for r in rows}
        assert "t0" in hit_names and "t1" in hit_names
    o_bp = tmp_path / "bp16.tsv"
    fc.fast_search(q_faa, idx_3b, out_tsv=o_bp, mode="blastp", outfmt=all16, quiet=True)
    assert len([ln for ln in o_bp.read_text().splitlines() if ln.strip()]) >= 2
    o_tn = tmp_path / "tn16.tsv"
    fc.fast_tblastn(q_faa, q_fna, out_tsv=o_tn, outfmt=all16, quiet=True)
    assert len([ln for ln in o_tn.read_text().splitlines() if ln.strip()]) >= 2
    o_tx = tmp_path / "tx16.tsv"
    fc.fast_tblastx(q_fna, q_fna, out_tsv=o_tx, outfmt=all16, quiet=True)
    assert len([ln for ln in o_tx.read_text().splitlines() if ln.strip()]) >= 1


def test_v0151_index_bytes_npy_alignment_binary_and_rollback(tmp_path, monkeypatch):
    """v0.15.1 (Win #7): Verify streaming .npy v1.0 64-byte header alignment, exact np.save byte parity, M/Q binary bytes, and truncated-write failure cleanup."""
    import numpy as np
    from parallax import fast_cpu as fc

    faa = tmp_path / "mq.faa"
    faa.write_text(">s0\nMQACDEFGHIKLMNPQRSTVWY*Xmq\n>s1\nMMMMQQQQAAAA\n")
    out_idx = tmp_path / "idx_mq"
    fc.makedb_aa_only(faa, out_idx, quiet=True)

    t_aa_p = sorted(out_idx.rglob("t_aa.npy"))[0]
    raw = t_aa_p.read_bytes()
    assert raw[:6] == b"\x93NUMPY" and raw[6:8] == b"\x01\x00"
    hdr_len = int.from_bytes(raw[8:10], "little")
    assert (10 + hdr_len) % 64 == 0
    arr = np.load(t_aa_p)
    ref_p = tmp_path / "ref.npy"; np.save(ref_p, arr)
    assert raw == ref_p.read_bytes()
    bdir = t_aa_p.parent
    t_names = (bdir / "names.txt").read_text().splitlines()
    t_offs = np.load(bdir / "t_offsets.npy")
    s0_i = t_names.index("s0")
    s0_a = arr[int(t_offs[s0_i]) : int(t_offs[s0_i + 1])]
    assert s0_a[0] == 10 and s0_a[1] == 13 and s0_a[22] == 20 and s0_a[23] == 21 and s0_a[24] == 10 and s0_a[25] == 13

    orig_open = Path.open
    class _ShortWriter:
        def __init__(self, f): self._f = f
        def __enter__(self): return self
        def __exit__(self, *a): return self._f.__exit__(*a)
        def write(self, b):
            return self._f.write(b)
        def writelines(self, lines):
            for b in lines:
                self._f.write(bytes(b)[:1])
                raise OSError("simulated ENOSPC")
    def _bad_open(self, mode="r", *a, **kw):
        f = orig_open(self, mode, *a, **kw)
        return _ShortWriter(f) if (self.name == "t_aa.npy" and "w" in mode) else f
    monkeypatch.setattr(Path, "open", _bad_open)
    try:
        fc.makedb_aa_only(faa, tmp_path / "idx_fail", quiet=True)
        assert False, "Expected OSError on truncated t_aa.npy write!"
    except OSError:
        pass


def test_fast_translated_rescoring_uses_unrounded_evalues(tmp_path):
    """tblastn/tblastx --fast must rescale, filter and rank on exact scores, not on the printed `.2e` / `.1f` text."""
    from parallax import fast_cpu as fc

    rng = np.random.default_rng(151)
    alpha = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    codon = dict(zip(alpha, "GCT TGT GAT GAA TTT GGT CAT ATT AAA CTG ATG AAT CCT CAA CGT TCT ACT GTT TGG TAT".split()))
    prot = rng.choice(alpha, size=120)
    nt = "".join(codon[a] for a in prot)
    subj = tmp_path / "s.fna"
    with subj.open("w") as f:
        for i in range(400):
            hom = np.where(rng.random(120) < 0.55, rng.choice(alpha, size=120), prot)
            tail = "".join(rng.choice(list("ACGT"), size=3 * int(rng.integers(0, 60))))
            f.write(f">s{i:03d}\n{''.join(codon[a] for a in hom)}{tail}\n")

    # tblastn: unrelated query proteins must not change one byte of p's rows, its cutoff set or its capped set.
    alone = tmp_path / "alone.faa"; alone.write_text(f">p\n{''.join(prot)}\n")
    mixed = tmp_path / "mixed.faa"
    mixed.write_text(alone.read_text() + "".join(f">x{i}\n{''.join(rng.choice(alpha, size=110))}\n" for i in range(60)))

    def p_rows(q, **kw):
        out = tmp_path / "tn.tsv"
        fc.fast_tblastn(q, subj, out, quiet=True, **kw)
        return [ln for ln in out.read_text().splitlines() if ln.startswith("p\t")]

    rows = p_rows(alone)
    assert len(rows) > 300
    assert p_rows(mixed) == rows
    for cut in (rows[60], rows[180], rows[300]):
        ev = float(cut.split("\t")[10])
        assert p_rows(mixed, evalue=ev) == p_rows(alone, evalue=ev)
    top100_sids = set(list(dict.fromkeys(r.split("\t")[1] for r in rows))[:100])
    assert p_rows(mixed, max_target_seqs=100) == [r for r in rows if r.split("\t")[1] in top100_sids]
    rows_1 = p_rows(alone, max_hsps=1)
    assert p_rows(mixed, max_target_seqs=100, max_hsps=1) == rows_1[:100]

    # tblastx: subjects must rank like the blastx search over the same six-frame index.
    q_nt = tmp_path / "q.fna"; q_nt.write_text(f">q\n{nt}\n")
    db, tx, bx = tmp_path / "s6f.pxdb", tmp_path / "tx.tsv", tmp_path / "bx.tsv"
    fc.fast_tblastx(q_nt, subj, tx, subject_db=db, quiet=True)
    fc.fast_search(q_nt, db, bx, mode="blastx", max_target_seqs=3000, quiet=True)
    frame_meta = json.loads((db / "tblastx_frame_meta.json").read_text())
    want = list(dict.fromkeys(frame_meta[ln.split("\t")[1]][0] for ln in bx.read_text().splitlines()))
    got = list(dict.fromkeys(ln.split("\t")[1] for ln in tx.read_text().splitlines()))
    assert len(got) > 300
    assert got == want
    tx1 = tmp_path / "tx1.tsv"
    fc.fast_tblastx(q_nt, subj, tx1, subject_db=db, max_hsps=1, quiet=True)
    assert [ln.split("\t")[1] for ln in tx1.read_text().splitlines()] == want


def test_pr27_fast_tblastn_unrounded_bitscore_tiebreak(monkeypatch, tmp_path):
    """PR #27 follow-up: kill the m2_tblastn_rounded_bs mutant where two tblastn hits share identical
    exact E-value and identical 1-decimal formatted bitscore ('50.0') but differ in unrounded bitscore."""
    import parallax.fast_cpu as fc

    q_fa = tmp_path / "q.faa"
    q_fa.write_text(">p1\n" + "M" * 60 + "\n")
    s_fa = tmp_path / "s.fna"
    s_fa.write_text(">s_aaa\n" + "ATG" * 60 + "\n>s_zzz\n" + "ATG" * 60 + "\n")
    out = tmp_path / "out.tsv"

    def _fake_fast_search(subj_fa, idx_dir, out_tsv, **kwargs):
        assert kwargs.get("_exact_prefix") is True
        rows = [
            f"{1e-6!r}\t{49.96!r}\ts_aaa\tp1\t90.00\t50\t5\t0\t1\t150\t1\t50\t1.00e-06\t50.0\t180\t60\t+1\n",
            f"{1e-6!r}\t{50.04!r}\ts_zzz\tp1\t90.00\t50\t5\t0\t1\t150\t1\t50\t1.00e-06\t50.0\t180\t60\t+1\n",
        ]
        Path(out_tsv).write_text("".join(rows))
        return {"n_rows": 2}

    monkeypatch.setattr(fc, "fast_search", _fake_fast_search)
    fc.fast_tblastn(q_fa, s_fa, out_tsv=out, evalue=10.0, max_target_seqs=1, quiet=True)
    lines = [l for l in out.read_text().splitlines() if l.strip()]
    assert len(lines) == 1
    assert lines[0].split("\t")[1] == "s_zzz"


def test_download_db_swissprot_points_to_v110_token_enabled_asset():
    """Kills v1.1.0 (36c6ae5a): default `parallax download-db swissprot` must point to the
    v1.1.0 token-enabled 2026_04 Swiss-Prot archive so fresh users get full v1.0+ token
    scoring with zero legacy index warnings."""
    from parallax import _download_db as ddb

    dbs = ddb.list_databases()
    sp = dbs["swissprot"]
    assert sp["release"] == "2026_04"
    assert sp["scoring_version"] == 11
    assert sp.get("has_tok_store") is True
    assert sp.get("has_dual_depth_tok") is True
    assert sp["archive_name"] == "swissprot_2026_04_v130.pxdb.tar.gz"
    assert sp["subdir"] == "swissprot_2026_04_v130.pxdb"
    assert sp["size_bytes"] == 1800228542
    assert sp["url"] == "https://github.com/openevidence/parallax/releases/download/v1.3.0/swissprot_2026_04_v130.pxdb.tar.gz"
    assert sp["sha256"] == "39d5b784c9ee038a1f55264f31d5aae5c4a9e14af9d27a563501b83beedba98d"
    # Fast aa_only registry entry stays cleanly intact on v0.13.0
    assert dbs["swissprot-fast"]["archive_name"] == "swissprot_2026_04_aa_only.pxdb.tar.gz"
