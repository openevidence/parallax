"""Command-line interface for PARALLAX (makedb, blastx, blastp, tblastn, tblastx, download-db, build-native)."""

from __future__ import annotations
import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__
from ._defaults import DEFAULT_BLOCK_AA_LIMIT, DEFAULT_CHUNK_NT


def _positive_int(val: str) -> int:
    try:
        n = int(val)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid positive int value: {val!r}") from exc
    if n < 1:
        raise argparse.ArgumentTypeError(f"--threads must be >= 1, got {n}")
    return n


def _apply_threads(threads: int | None, skip_heavy_imports: bool = False):
    if threads is None or threads <= 0:
        return
    t = str(int(threads))
    os.environ["OMP_NUM_THREADS"] = t
    os.environ["OPENBLAS_NUM_THREADS"] = t
    os.environ["MKL_NUM_THREADS"] = t
    os.environ["NUMBA_NUM_THREADS"] = t
    if skip_heavy_imports:
        return
    try:
        import torch
        torch.set_num_threads(int(threads))
    except Exception:
        pass
    try:
        # A new interpreter reads NUMBA_NUM_THREADS at its first fallback.
        # Embedded callers may already have an initialized thread pool.
        numba = sys.modules.get("numba")
        if numba is not None:
            numba.set_num_threads(min(int(threads), numba.config.NUMBA_NUM_THREADS))
    except Exception:
        pass


def _find_shared_libgomp(cxx_path: str) -> str | None:
    if sys.platform != "linux":
        return None
    cxx_dir = Path(cxx_path).resolve().parent
    for p in [
        cxx_dir.parent / "lib" / "libgomp.so.1",
        Path("/usr/lib/x86_64-linux-gnu/libgomp.so.1"),
        Path("/usr/lib/aarch64-linux-gnu/libgomp.so.1"),
        Path("/usr/lib64/libgomp.so.1"),
    ]:
        if p.exists():
            return str(p)
    return None


def _find_macos_libomp() -> tuple[str, str] | None:
    if sys.platform != "darwin":
        return None
    for base in (Path("/opt/homebrew/opt/libomp"), Path("/usr/local/opt/libomp")):
        inc = base / "include"
        lib = base / "lib"
        if (inc / "omp.h").exists() and (lib / "libomp.dylib").exists():
            return str(inc), str(lib)
    return None


def build_native(cxx: str = "auto", nvcc: str = "nvcc", cuda_arch: str = "auto"):
    """Compile host-optimized C++ (AVX-512/AVX2/ARM64) and optional CUDA shared libraries."""
    pkg_dir = Path(__file__).parent
    csrc = pkg_dir / "csrc"
    if cxx == "auto":
        cxx_bin = shutil.which("clang++") or shutil.which("g++") if sys.platform == "darwin" else (shutil.which("g++") or shutil.which("clang++"))
    else:
        cxx_bin = shutil.which(cxx) or (cxx if Path(cxx).exists() else None)

    if cxx_bin:
        try:
            obj = pkg_dir / "_parallax_fast.o"
            out_so = pkg_dir / ("libparallax_fast.dylib" if sys.platform == "darwin" else "libparallax_fast.so")
            is_arm64 = platform.machine().lower() in ("arm64", "aarch64")
            arch_flags = ["-mcpu=native"] if (sys.platform == "darwin" and is_arm64) else ["-march=native"]

            if sys.platform == "darwin":
                mac_omp = _find_macos_libomp()
                if mac_omp is not None:
                    omp_inc, omp_lib = mac_omp
                    ver_out = subprocess.run([cxx_bin, "--version"], capture_output=True, text=True).stdout.lower()
                    omp_flags = ["-Xpreprocessor", "-fopenmp"] if "clang" in ver_out else ["-fopenmp"]
                    c_cmd = [cxx_bin, "-O3", "-std=c++17", *arch_flags, *omp_flags, f"-I{omp_inc}", "-fPIC", "-c", str(csrc / "parallax_fast.cpp"), "-o", str(obj)]
                    l_cmd = [cxx_bin, "-shared", str(obj), f"-L{omp_lib}", "-lomp", f"-Wl,-rpath,{omp_lib}", "-o", str(out_so)]
                else:
                    c_cmd = [cxx_bin, "-O3", "-std=c++17", *arch_flags, "-fPIC", "-c", str(csrc / "parallax_fast.cpp"), "-o", str(obj)]
                    l_cmd = [cxx_bin, "-shared", str(obj), "-o", str(out_so)]
                subprocess.run(c_cmd, check=True)
                subprocess.run(l_cmd, check=True)
            else:
                subprocess.run([cxx_bin, "-O3", "-std=c++17", *arch_flags, "-fopenmp", "-fPIC", "-c", str(csrc / "parallax_fast.cpp"), "-o", str(obj)], check=True)
                libgomp = _find_shared_libgomp(cxx_bin)
                if libgomp:
                    link_cmd = [cxx_bin, "-shared", str(obj), libgomp, f"-Wl,-rpath,{Path(libgomp).parent}", "-o", str(out_so)]
                else:
                    link_cmd = [cxx_bin, "-shared", "-fopenmp", str(obj), "-o", str(out_so)]
                subprocess.run(link_cmd, check=True)
            obj.unlink(missing_ok=True)
            print(f"Built {out_so}")
            seq_src = csrc / "parallax_seqcpu.cpp"
            if seq_src.is_file():
                seq_so = pkg_dir / ("libparallax_seqcpu.dylib" if sys.platform == "darwin" else "libparallax_seqcpu.so")
                seq_flags = ["-O3", "-fno-fast-math", "-ffp-contract=off", "-std=c++17", "-fPIC", "-shared"]
                if sys.platform != "darwin":
                    seq_flags.append("-fopenmp")
                subprocess.run([cxx_bin, *seq_flags, str(seq_src), "-o", str(seq_so)], check=True)
                print(f"Built {seq_so}")
        except subprocess.CalledProcessError as e:
            print(f"CPU C++ build failed ({e}); bundled/Numba fallback remains active.")
    else:
        print(f"Skipping CPU C++ build: {cxx} not found (bundled/Numba fallback remains active).")

    nvcc_bin = shutil.which(nvcc) or (nvcc if Path(nvcc).exists() else None)
    if nvcc_bin:
        arch = cuda_arch
        if arch == "auto":
            import torch
            if torch.cuda.is_available():
                maj, mn = torch.cuda.get_device_capability(0)
                arch = f"sm_{maj}{mn}"
            else:
                arch = "sm_80"
        out_cu = pkg_dir / "libparallax_cuda.so"
        try:
            subprocess.run(
                [nvcc_bin, "-O3", "--fmad=false", "-std=c++17", *(["-ccbin", str(cxx_bin)] if cxx_bin else []), f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC", str(csrc / "fsw3_dual_cuda.cu"), "-o", str(out_cu)],
                check=True,
            )
            print(f"Built {out_cu} (arch={arch})")
        except subprocess.CalledProcessError as e:
            print(f"CUDA build failed ({e}); CPU backend remains active.")
    else:
        print(f"Skipping CUDA build: {nvcc} not found.")


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser(
        prog="parallax",
        description="PARALLAX: Zero-tuning structural-evolutionary sequence aligner (blastx, blastp, tblastn, tblastx).",
    )
    p.add_argument("--version", action="version", version=f"parallax {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    # makedb
    p_db = sub.add_parser("makedb", help="Build a block-sharded mmap PARALLAX protein database (.pxdb)")
    p_db.add_argument("-i", "--in", dest="target_fasta", required=True, help="Target protein FASTA (or .gz / '-')")
    p_db.add_argument("-d", "--db", required=True, help="Output .pxdb index directory")
    p_db.add_argument("--model-dir", default=None)
    p_db.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    p_db.add_argument("--threads", type=_positive_int, default=None, help="CPU thread limit")
    p_db.add_argument("--block-aa", type=int, default=DEFAULT_BLOCK_AA_LIMIT, help="Residues per mmap DB block")
    p_db.add_argument("--fast", action="store_true", help="Build a lightweight sequence-only CPU index (~220 MB for Swiss-Prot, zero neural encoder)")
    p_db.add_argument("--resume", action="store_true", help="Reuse verified completed blocks and unchanged certified records in an existing index directory")
    p_db.add_argument("-q", "--quiet", action="store_true")

    # blastx
    p_bx = sub.add_parser("blastx", help="Translated DNA/RNA -> protein search (native frameshifts + chaining)")
    p_bx.add_argument("-d", "--db", required=True, help="PARALLAX .pxdb index directory")
    p_bx.add_argument("-q", "--query", required=True, help="Query FASTA/FASTQ (plain, .gz, or '-' for stdin)")
    p_bx.add_argument("-o", "--out", required=True, help="Output BLAST tabular TSV (plain, .gz, or '-' for stdout)")
    p_bx.add_argument("-e", "--evalue", type=float, default=10.0, help="E-value threshold (default 10.0)")
    p_bx.add_argument("-k", "--max-target-seqs", type=int, default=500, help="Max target sequences per query")
    p_bx.add_argument("--max-hsps", type=int, default=1, help="Max non-overlapping HSPs per (query, target)")
    p_bx.add_argument("--genetic-code", type=int, default=1, help="NCBI genetic code table (default 1; e.g. 2, 4, 5, 6, 11)")
    p_bx.add_argument("-n", "--num-iterations", type=int, choices=[1, 2], default=2, help="Number of aligned-footprint 3Di profile iterations: 1 (single-pass) or 2 (default)")
    p_bx.add_argument("--outfmt", default=None, help="Space-separated columns (default standard 12-col outfmt 6; optional qlen slen qcovhsp frames)")
    p_bx.add_argument("--chunk-nt", type=int, default=None, help="Streaming query chunk size in nt (default: 3,000,000 structural; 10,000,000 --fast)")
    p_bx.add_argument("--threads", type=_positive_int, default=None, help="CPU thread limit")
    p_bx.add_argument("--model-dir", default=None)
    p_bx.add_argument("--device", default="auto")
    p_bx.add_argument("--fast", action="store_true", help="Fast CPU sequence-only search (zero GPU, zero neural encoder; reuses full or --fast .pxdb)")
    p_bx.add_argument("--quiet", action="store_true")

    # blastp
    p_bp = sub.add_parser("blastp", help="Protein -> protein remote homology search (native stride-1 DP)")
    p_bp.add_argument("-d", "--db", required=True)
    p_bp.add_argument("-q", "--query", required=True)
    p_bp.add_argument("-o", "--out", required=True)
    p_bp.add_argument("-e", "--evalue", type=float, default=10.0)
    p_bp.add_argument("-k", "--max-target-seqs", type=int, default=500)
    p_bp.add_argument("-n", "--num-iterations", type=int, choices=[1, 2], default=2, help="Number of aligned-footprint 3Di profile iterations: 1 (single-pass) or 2 (default)")
    p_bp.add_argument("--outfmt", default=None)
    p_bp.add_argument("--chunk-aa", type=int, default=DEFAULT_CHUNK_NT // 3)
    p_bp.add_argument("--threads", type=_positive_int, default=None)
    p_bp.add_argument("--model-dir", default=None)
    p_bp.add_argument("--device", default="auto")
    p_bp.add_argument("--fast", action="store_true", help="Fast CPU sequence-only search (zero GPU, zero neural encoder; reuses full or --fast .pxdb)")
    p_bp.add_argument("--quiet", action="store_true")

    # tblastn
    p_tn = sub.add_parser("tblastn", help="Protein -> translated DNA/RNA search (multi-copy HSPs)")
    p_tn.add_argument("-q", "--query", required=True)
    p_tn.add_argument("-s", "--subject", required=True)
    p_tn.add_argument("-o", "--out", required=True)
    p_tn.add_argument("-e", "--evalue", type=float, default=10.0)
    p_tn.add_argument("-k", "--max-target-seqs", type=int, default=500)
    p_tn.add_argument("--genetic-code", type=int, default=1)
    p_tn.add_argument("--query-db", default=None, help="Optional persistent .pxdb of query proteins")
    p_tn.add_argument("--outfmt", default=None)
    p_tn.add_argument("--threads", type=_positive_int, default=None)
    p_tn.add_argument("--model-dir", default=None)
    p_tn.add_argument("--device", default="auto")
    p_tn.add_argument("--fast", action="store_true", help="Fast CPU sequence-only search (zero GPU, zero neural encoder; reuses full or --fast .pxdb)")
    p_tn.add_argument("--quiet", action="store_true")

    # tblastx
    p_tx = sub.add_parser("tblastx", help="Symmetric translated DNA/RNA -> translated DNA/RNA search")
    p_tx.add_argument("-q", "--query", required=True)
    p_tx.add_argument("-s", "--subject", required=True)
    p_tx.add_argument("-o", "--out", required=True)
    p_tx.add_argument("-e", "--evalue", type=float, default=10.0)
    p_tx.add_argument("-k", "--max-target-seqs", type=int, default=500)
    p_tx.add_argument("--genetic-code", type=int, default=1)
    p_tx.add_argument("--subject-db", default=None, help="Optional persistent .pxdb cache for 6-frame subject")
    p_tx.add_argument("--outfmt", default=None)
    p_tx.add_argument("--threads", type=_positive_int, default=None)
    p_tx.add_argument("--model-dir", default=None)
    p_tx.add_argument("--device", default="auto")
    p_tx.add_argument("--fast", action="store_true", help="Fast CPU sequence-only search (zero GPU, zero neural encoder; reuses full or --fast .pxdb)")
    p_tx.add_argument("--quiet", action="store_true")

    # download-db
    p_dl = sub.add_parser("download-db", help="Download a prebuilt, SHA-256-verified PARALLAX reference database")
    p_dl.add_argument("name", nargs="?", default=None, help="Database name (e.g. swissprot; omit with --list)")
    p_dl.add_argument("--fast", action="store_true", help="Download the compact sequence-only index (for --fast CPU search)")
    p_dl.add_argument("-o", "--out", dest="out_dir", default=None, help="Destination directory (default $PARALLAX_DB_DIR or ~/.local/share/parallax/db)")
    p_dl.add_argument("--force", action="store_true", help="Re-download even if already installed")
    p_dl.add_argument("--list", action="store_true", help="List available prebuilt databases and exit")
    p_dl.add_argument("-q", "--quiet", action="store_true")

    # build-native
    p_bn = sub.add_parser("build-native", help="Compile host-optimized AVX-512/AVX2 C++ and optional CUDA libraries")
    p_bn.add_argument("--cxx", default="auto")
    p_bn.add_argument("--nvcc", default="nvcc")
    p_bn.add_argument("--cuda-arch", default="auto")

    args = p.parse_args(argv)
    is_light = bool(getattr(args, "fast", False) or args.cmd == "download-db")
    # Start checksum I/O before importing torch, unless the user explicitly
    # asked for one CPU thread. Never touch model files on the --fast path.
    if (not is_light and args.cmd != "build-native" and args.threads != 1
            and (args.device == "auto" or args.device.startswith("cuda"))):
        from ._checkpoint import overlap_digest
        with overlap_digest(args.model_dir, parallel_compiler=args.threads is None or args.threads > 2):
            return _run(args, is_light)
    return _run(args, is_light)


def _run(args, is_light):
    if getattr(args, "threads", None):
        _apply_threads(args.threads, skip_heavy_imports=is_light)

    if args.cmd == "download-db":
        from ._download_db import download_db, list_databases
        if args.list or not args.name:
            dbs = list_databases()
            for k, v in dbs.items():
                sz_mb = v.get("size_bytes", 0) / 1e6
                print(f"{k:16s}  {sz_mb:6.1f} MB  [{v.get('provider','github')}]  {v.get('title','')}")
            return
        path = download_db(args.name, dest_dir=args.out_dir, fast=args.fast, force=args.force, quiet=args.quiet)
        print(path)
    elif args.cmd == "build-native":
        build_native(args.cxx, args.nvcc, args.cuda_arch)
    elif args.cmd == "makedb":
        if args.fast:
            from .fast_cpu import makedb_aa_only
            makedb_aa_only(args.target_fasta, args.db, block_aa_limit=args.block_aa, quiet=args.quiet)
        else:
            from .engine import index
            index(
                args.target_fasta, args.db, model_dir=args.model_dir, device=args.device,
                block_aa_limit=args.block_aa, resume=args.resume, quiet=args.quiet,
            )
    elif args.cmd == "blastx":
        if args.fast:
            from .fast_cpu import fast_search
            fast_search(
                args.query, args.db, out_tsv=args.out, mode="blastx",
                genetic_code=args.genetic_code, evalue=args.evalue,
                max_target_seqs=args.max_target_seqs, outfmt=args.outfmt, chunk_size=(args.chunk_nt if args.chunk_nt is not None else DEFAULT_CHUNK_NT), quiet=args.quiet,
            )
        else:
            from .engine import DEFAULT_STRUCTURAL_CHUNK_NT, search
            search(
                args.query, args.db, out_tsv=args.out, model_dir=args.model_dir, device=args.device,
                evalue=args.evalue, max_target_seqs=args.max_target_seqs, max_hsps=args.max_hsps,
                genetic_code=args.genetic_code, outfmt=args.outfmt,
                chunk_nt=(args.chunk_nt if args.chunk_nt is not None else DEFAULT_STRUCTURAL_CHUNK_NT),
                num_iterations=args.num_iterations,
                return_hits=False, quiet=args.quiet,
            )
    elif args.cmd == "blastp":
        if args.fast:
            from .fast_cpu import fast_search
            fast_search(
                args.query, args.db, out_tsv=args.out, mode="blastp",
                evalue=args.evalue, max_target_seqs=args.max_target_seqs, outfmt=args.outfmt, chunk_size=args.chunk_aa, quiet=args.quiet,
            )
        else:
            from .modes import blastp
            blastp(
                args.query, args.db, out_tsv=args.out, model_dir=args.model_dir, device=args.device,
                evalue=args.evalue, max_target_seqs=args.max_target_seqs, outfmt=args.outfmt,
                chunk_aa=args.chunk_aa, num_iterations=args.num_iterations, return_hits=False, quiet=args.quiet,
            )
    elif args.cmd == "tblastn":
        if args.fast:
            from .fast_cpu import fast_tblastn
            fast_tblastn(
                args.query, args.subject, out_tsv=args.out, genetic_code=args.genetic_code,
                evalue=args.evalue, max_target_seqs=args.max_target_seqs,
                query_db=args.query_db, outfmt=args.outfmt, quiet=args.quiet,
            )
        else:
            from .modes import tblastn
            tblastn(
                args.query, args.subject, out_tsv=args.out, model_dir=args.model_dir, device=args.device,
                evalue=args.evalue, max_target_seqs=args.max_target_seqs, genetic_code=args.genetic_code,
                query_db=args.query_db, outfmt=args.outfmt, quiet=args.quiet,
            )
    elif args.cmd == "tblastx":
        if args.fast:
            from .fast_cpu import fast_tblastx
            fast_tblastx(
                args.query, args.subject, out_tsv=args.out, genetic_code=args.genetic_code,
                evalue=args.evalue, max_target_seqs=args.max_target_seqs,
                subject_db=args.subject_db, outfmt=args.outfmt, quiet=args.quiet,
            )
        else:
            from .modes import tblastx
            tblastx(
                args.query, args.subject, out_tsv=args.out, model_dir=args.model_dir, device=args.device,
                evalue=args.evalue, max_target_seqs=args.max_target_seqs, genetic_code=args.genetic_code,
                subject_db=args.subject_db, outfmt=args.outfmt, quiet=args.quiet,
            )


if __name__ == "__main__":
    main()
