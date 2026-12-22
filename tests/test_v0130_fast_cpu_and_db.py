"""Unit tests for PARALLAX v0.13.0: zero-torch `--fast` CPU mode (makedb/blastx/blastp/tblastn/tblastx),
runtime AVX2-vs-scalar bit parity, invariance, no silent downgrade, and safe stdlib `download-db`.
"""
from __future__ import annotations

import http.server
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
    fc.fast_tblastn(q1, chr_fa, o1, evalue=1e-3, quiet=True)
    fc.fast_tblastn(q500, chr_fa, o500, evalue=1e-3, quiet=True)
    h1 = [l.split("\t")[10] for l in o1.read_text().splitlines() if l.startswith("p_hit\tchr1")]
    h500 = [l.split("\t")[10] for l in o500.read_text().splitlines() if l.startswith("p_hit\tchr1")]
    assert len(h1) == 1 and len(h500) == 1
    assert abs(float(h500[0]) - float(h1[0])) / max(1e-300, float(h1[0])) < 0.05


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
    assert lib.parallax_seqcpu_abi_version() == 4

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


def test_v0150_two_hit_diag_dedup_and_query_shuffle_invariance(tmp_path):
    """v0.15.0: Verify ABI v4 6-shape Altschul 2-hit + diagonal dedup is query-order and revcomp invariant."""
    import random
    from parallax import fast_cpu as fc

    lib = fc._load_seqcpu_lib()
    assert lib.parallax_seqcpu_abi_version() == 4
    assert fc.FAST_N_SHAPES == 6
    assert fc.FAST_DIAG_WIN == 48

    rng = random.Random(2026015)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    targets = [(f"t{i}", "".join(rng.choices(aa, k=160))) for i in range(40)]
    t_faa = tmp_path / "targets.faa"
    t_faa.write_text("".join(f">{n}\n{s}\n" for n, s in targets))
    idx_d = tmp_path / "idx"
    fc.makedb_aa_only(t_faa, idx_d, quiet=True)

    # Plant diverged homologs with multiple mutated segments so 2-hit diagonal pairing is exercised.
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
    """v0.15.0 R2: Verify top_k <= 0 and empty query/target inputs return cleanly without UB or abort."""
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
