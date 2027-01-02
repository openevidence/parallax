"""Command-line interface for PARALLAX (makedb, blastx, blastp, tblastn, tblastx, download-db, search, build-native)."""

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


def _device_list(value):
    try:
        cards = tuple(int(i) for i in value.split(','))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated CUDA indices") from exc
    if min(cards) < 0 or len(set(cards)) != len(cards):
        raise argparse.ArgumentTypeError("expected distinct nonnegative CUDA indices")
    return cards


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
        # New libraries read OMP_NUM_THREADS on import. Only an existing
        # CPU pool needs a call into an already initialized framework.
        loaded = sys.modules.get('torch')
        if loaded is not None:
            loaded.set_num_threads(int(threads))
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


def _is_dir_writable(d: Path) -> bool:
    if not d.is_dir() or not os.access(d, os.W_OK | os.X_OK):
        return False
    probe = d / f".parallax_write_probe_{os.getpid()}"
    try:
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _resolve_native_out_dir(pkg_dir: Path, user_cache: bool = False) -> Path:
    """Return writable output directory for `parallax build-native` (auto-fallback to versioned user cache)."""
    from ._native_loader import _native_cache_dir
    if user_cache or not _is_dir_writable(pkg_dir):
        return _native_cache_dir(create=True)
    return pkg_dir


def build_native(
    cxx: str = "auto",
    nvcc: str = "nvcc",
    cuda_arch: str = "auto",
    user_cache: bool = False,
    pkg_dir: Path | None = None,
):
    """Compile host-optimized C++ (AVX-512/AVX2/ARM64) and optional CUDA shared libraries."""
    src_pkg = Path(pkg_dir) if pkg_dir is not None else Path(__file__).parent
    csrc = src_pkg / "csrc"
    out_dir = _resolve_native_out_dir(src_pkg, user_cache=user_cache)
    ext = ".dylib" if sys.platform == "darwin" else ".so"

    if cxx == "auto":
        cxx_bin = shutil.which("clang++") or shutil.which("g++") if sys.platform == "darwin" else (shutil.which("g++") or shutil.which("clang++"))
    else:
        cxx_bin = shutil.which(cxx) or (cxx if Path(cxx).exists() else None)

    if cxx_bin:
        try:
            is_arm64 = platform.machine().lower() in ("arm64", "aarch64")
            arch_flags = ["-mcpu=native"] if (sys.platform == "darwin" and is_arm64) else ["-march=native"]
            mac_omp = _find_macos_libomp() if sys.platform == "darwin" else None
            ver_out = subprocess.run([cxx_bin, "--version"], capture_output=True, text=True).stdout.lower() if sys.platform == "darwin" else ""
            libgomp = _find_shared_libgomp(cxx_bin) if sys.platform != "darwin" else None

            def _compile_cpp(src_file: Path, stem: str, extra_cflags: list[str]):
                obj = out_dir / f"_{stem}_{os.getpid()}.o"
                out_so = out_dir / f"{stem}{ext}"
                try:
                    if sys.platform == "darwin":
                        if mac_omp is not None:
                            omp_inc, omp_lib = mac_omp
                            omp_flags = ["-Xpreprocessor", "-fopenmp"] if "clang" in ver_out else ["-fopenmp"]
                            c_cmd = [cxx_bin, "-O3", "-std=c++17", *extra_cflags, *arch_flags, *omp_flags, f"-I{omp_inc}", "-fPIC", "-c", str(src_file), "-o", str(obj)]
                            l_cmd = [cxx_bin, "-shared", str(obj), f"-L{omp_lib}", "-lomp", f"-Wl,-rpath,{omp_lib}", "-o", str(out_so)]
                        else:
                            c_cmd = [cxx_bin, "-O3", "-std=c++17", *extra_cflags, *arch_flags, "-fPIC", "-c", str(src_file), "-o", str(obj)]
                            l_cmd = [cxx_bin, "-shared", str(obj), "-o", str(out_so)]
                    else:
                        c_cmd = [cxx_bin, "-O3", "-std=c++17", *extra_cflags, *arch_flags, "-fopenmp", "-fPIC", "-c", str(src_file), "-o", str(obj)]
                        if libgomp:
                            l_cmd = [cxx_bin, "-shared", str(obj), libgomp, f"-Wl,-rpath,{Path(libgomp).parent}", "-o", str(out_so)]
                        else:
                            l_cmd = [cxx_bin, "-shared", "-fopenmp", str(obj), "-o", str(out_so)]
                    subprocess.run(c_cmd, check=True)
                    subprocess.run(l_cmd, check=True)
                finally:
                    obj.unlink(missing_ok=True)
                print(f"Built {out_so}")

            _compile_cpp(csrc / "parallax_fast.cpp", "libparallax_fast", ["-fno-fast-math", "-ffp-contract=off"])
            arr_src = csrc / "host_arrays.cpp"
            if arr_src.is_file():
                _compile_cpp(arr_src, "libparallax_arrays", ["-fno-fast-math", "-ffp-contract=off"])
            seq_src = csrc / "parallax_seqcpu.cpp"
            if seq_src.is_file():
                _compile_cpp(seq_src, "libparallax_seqcpu", ["-fno-fast-math", "-ffp-contract=off"])
            struct_so = out_dir / f"libparallax_struct3d{ext}"
            threads = [] if sys.platform == "darwin" else ["-pthread"]
            subprocess.run([cxx_bin, "-O3", "-std=c++17", "-ffp-contract=off", *arch_flags, *threads, "-fPIC", "-shared", str(csrc / "parallax_struct3d.cpp"), "-o", str(struct_so)], check=True)
            print(f"Built {struct_so}")
        except subprocess.CalledProcessError as e:
            print(f"CPU C++ build failed ({e}); bundled/Numba fallback remains active.")
    else:
        print(f"Skipping CPU C++ build: {cxx} not found (bundled/Numba fallback remains active).")

    nvcc_bin = shutil.which(nvcc) or (nvcc if Path(nvcc).exists() else None)
    if nvcc_bin:
        arch = cuda_arch
        if arch == "auto":
            from . import _cuda_runtime as driver
            try:
                active = driver.get_device_properties(0)
                arch = f"sm_{active.major}{active.minor}"
            except (OSError, AttributeError, driver.DriverError):
                arch = "sm_80"
        out_cu = out_dir / "libparallax_cuda.so"
        try:
            subprocess.run(
                [nvcc_bin, "-O3", "--fmad=false", "-std=c++17", *(["-ccbin", str(cxx_bin)] if cxx_bin else []), f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC", str(csrc / "fsw3_dual_cuda.cu"), "-o", str(out_cu)],
                check=True,
            )
            print(f"Built {out_cu} (arch={arch})")
        except subprocess.CalledProcessError as e:
            print(f"CUDA build failed ({e}); CPU backend remains active.")
        else:
            from ._cuda_build import build_image
            if out_dir == src_pkg:
                image = src_pkg / "_native" / "encoder.fatbin"
                image.parent.mkdir(parents=True, exist_ok=True)
            else:
                image = out_dir / "encoder.fatbin"
            flags = ["-ccbin", str(cxx_bin)] if cxx_bin else []
            try:
                build_image(nvcc_bin, csrc / "encoder.cu", image, flags)
            except subprocess.CalledProcessError as e:
                print(f"CUDA encoder build failed ({e}); existing GPU backends are unchanged.")
            else:
                print(f"Built {image}")
    else:
        print(f"Skipping CUDA build: {nvcc} not found.")


def _run_structures(args) -> bool:
    """Structure files go to the structure engine, whichever command they are given to. Returns True when handled."""
    if args.cmd not in ("makedb", "blastp", "search"):
        return False
    from ._structure_io import is_structure_input
    if args.cmd == "makedb":
        if not is_structure_input(args.target_fasta):
            return False
        from .struct3d import makedb
        makedb(args.target_fasta, args.db, threads=args.threads, quiet=args.quiet)
        return True
    from .struct3d import is_structure_db, search_structures
    query, db = is_structure_input(args.query), is_structure_db(args.db) or is_structure_input(args.db)
    if not query and not db and args.cmd == "blastp":
        return False
    if not (query and db):
        raise ValueError("structure search needs structures on both sides: give structure files as the query, and structure files or a database built from them as the target")
    search_structures(args.query, args.db, out=args.out, evalue=args.evalue, max_target_seqs=args.max_target_seqs, outfmt=args.outfmt, threads=args.threads, quiet=args.quiet)
    return True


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
    gpu = p_db.add_mutually_exclusive_group()
    gpu.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    gpu.add_argument("--devices", type=_device_list, help="Index canonical chunks on identical CUDA cards, e.g. 0,1,2,3")
    p_db.add_argument("--threads", type=_positive_int, default=None, help="CPU thread limit")
    p_db.add_argument("--block-aa", type=int, default=DEFAULT_BLOCK_AA_LIMIT, help="Residues per mmap DB block")
    p_db.add_argument("--fast", action="store_true", help="Build a lightweight sequence-only CPU index (~220 MB for Swiss-Prot, zero neural encoder)")
    p_db.add_argument("--resume", action="store_true", help="Reuse verified completed blocks and unchanged certified records in an existing index directory")
    p_db.add_argument("-q", "--quiet", action="store_true")

    def _add_pbx_args(sp):
        sp.add_argument("--pbx", default=None, help="Optional Panbiota .pbx file or URL to select expressed/marker query IDs from -q FASTA")
        sp.add_argument("--pbx-select", choices=["auto", "markers", "expressed", "all"], default="auto", help="Feature selection mode for .pbx query ingestion (default: auto)")
        sp.add_argument("--pbx-cluster", default=None, help="Optional .pbx cluster index or category name for marker/expression selection")
        sp.add_argument("--pbx-top-k", type=_positive_int, default=None, help="Optional max number of .pbx query IDs to select")
        sp.add_argument("--pbx-min-cells", type=_positive_int, default=1, help="Minimum detected cells for .pbx expressed selection (default: 1)")

    # blastx
    p_bx = sub.add_parser("blastx", help="Translated DNA/RNA -> protein search (native frameshifts + chaining)")
    p_bx.add_argument("-d", "--db", required=True, help="PARALLAX .pxdb index directory")
    p_bx.add_argument("-q", "--query", required=True, help="Query FASTA/FASTQ (plain, .gz, or '-' for stdin)")
    p_bx.add_argument("-o", "--out", required=True, help="Output BLAST tabular TSV (plain, .gz, or '-' for stdout)")
    p_bx.add_argument("-e", "--evalue", type=float, default=10.0, help="E-value threshold (default 10.0)")
    p_bx.add_argument("-k", "--max-target-seqs", type=int, default=500, help="Max target sequences per query")
    p_bx.add_argument("--max-hsps", type=_positive_int, default=1, help="Max non-overlapping HSPs per (query, target)")
    p_bx.add_argument("--genetic-code", type=int, default=1, help="NCBI genetic code table (default 1; e.g. 2, 4, 5, 6, 11)")
    p_bx.add_argument("-n", "--num-iterations", type=int, choices=[1, 2], default=2, help="Number of aligned-footprint 3Di profile iterations: 1 (single-pass) or 2 (default)")
    p_bx.add_argument("--outfmt", default=None, help="Output format: '6 [cols...]' (standard 12-col + stitle, salltitles, qlen, slen, qcovhsp, qcovs, scovhsp, qaln, taln, cigar, btop, gaps, positive, ppos, score, frames, qframe, sframe, n_fs, staxids) or 'a3m'")
    p_bx.add_argument("--chunk-nt", type=int, default=None, help="Streaming query chunk size in nt (default: 3,000,000 structural; 10,000,000 --fast)")
    p_bx.add_argument("--threads", type=_positive_int, default=None, help="CPU thread limit")
    p_bx.add_argument("--model-dir", default=None)
    p_bx.add_argument("--device", default="auto")
    p_bx.add_argument("--fast", action="store_true", help="Fast CPU sequence-only search (zero GPU, zero neural encoder; reuses full or --fast .pxdb)")
    _add_pbx_args(p_bx)
    p_bx.add_argument("--quiet", action="store_true")

    # blastp
    p_bp = sub.add_parser("blastp", help="Protein -> protein remote homology search (native stride-1 DP)")
    p_bp.add_argument("-d", "--db", required=True)
    p_bp.add_argument("-q", "--query", required=True)
    p_bp.add_argument("-o", "--out", required=True)
    p_bp.add_argument("-e", "--evalue", type=float, default=10.0)
    p_bp.add_argument("-k", "--max-target-seqs", type=int, default=500)
    p_bp.add_argument("--max-hsps", type=_positive_int, default=1, help="Max non-overlapping HSPs per (query, target)")
    p_bp.add_argument("-n", "--num-iterations", type=int, choices=[1, 2], default=2, help="Number of aligned-footprint 3Di profile iterations: 1 (single-pass) or 2 (default)")
    p_bp.add_argument("--outfmt", default=None)
    p_bp.add_argument("--chunk-aa", type=int, default=None)
    p_bp.add_argument("--threads", type=_positive_int, default=None)
    p_bp.add_argument("--model-dir", default=None)
    p_bp.add_argument("--device", default="auto")
    p_bp.add_argument("--fast", action="store_true", help="Fast CPU sequence-only search (zero GPU, zero neural encoder; reuses full or --fast .pxdb)")
    _add_pbx_args(p_bp)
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
    _add_pbx_args(p_tn)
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
    _add_pbx_args(p_tx)
    p_tx.add_argument("--quiet", action="store_true")

    # download-db
    p_dl = sub.add_parser("download-db", help="Download a prebuilt, SHA-256-verified PARALLAX reference database")
    p_dl.add_argument("name", nargs="?", default=None, help="Database name (e.g. swissprot; omit with --list)")
    p_dl.add_argument("--fast", action="store_true", help="Download the compact sequence-only index (for --fast CPU search)")
    p_dl.add_argument("-o", "--out", dest="out_dir", default=None, help="Destination directory (default $PARALLAX_DB_DIR or ~/.local/share/parallax/db)")
    p_dl.add_argument("--force", action="store_true", help="Re-download even if already installed")
    p_dl.add_argument("--list", action="store_true", help="List available prebuilt databases and exit")
    p_dl.add_argument("-q", "--quiet", action="store_true")

    # search (structures)
    p_s = sub.add_parser("search", help="Protein structure search and alignment (PDB/mmCIF files, folders, archives or a .pxdb built from them)")
    p_s.add_argument("query", help="Structure file (file.cif:B selects a chain), folder or archive")
    p_s.add_argument("db", help="Structure database from `parallax makedb`, or structure files")
    p_s.add_argument("-o", "--out", default="-", help="Output table or A3M path (default: standard output)")
    p_s.add_argument("-e", "--evalue", type=float, default=10.0)
    p_s.add_argument("-k", "--max-target-seqs", type=_positive_int, default=500)
    p_s.add_argument("--outfmt", default=None, help="'6 [columns]' (also tmscore, qtmscore, ttmscore, lddt, rmsd, u, t) or 'a3m'")
    p_s.add_argument("--threads", type=_positive_int, default=None)
    p_s.add_argument("-q", "--quiet", action="store_true")

    # build-native
    p_bn = sub.add_parser("build-native", help="Compile host-optimized AVX-512/AVX2 C++ and optional CUDA libraries")
    p_bn.add_argument("--cxx", default="auto")
    p_bn.add_argument("--nvcc", default="nvcc")
    p_bn.add_argument("--cuda-arch", default="auto")
    p_bn.add_argument("--user-cache", action="store_true", help="Compile into versioned $XDG_CACHE_HOME/parallax/native/ instead of site-packages")

    args = p.parse_args(argv)
    if args.cmd == "makedb" and args.devices:
        if args.fast:
            p.error("--devices requires the neural encoder")
        if args.threads is not None:
            if args.threads < len(args.devices):
                p.error("--threads must allow at least one worker per device")
            args.threads //= len(args.devices)
    is_light = bool(getattr(args, "fast", False) or args.cmd == "download-db")
    # Start checksum I/O before importing torch, unless the user explicitly
    # asked for one CPU thread. Never touch model files on the --fast path.
    from ._errors import DownloadError, OptionalDependencyError
    from ._outfmt import InputFormatError
    try:
        try:
            if _run_structures(args):
                return
        except (ValueError, OSError, RuntimeError) as exc:
            print(f"parallax: error: {exc}", file=sys.stderr)
            raise SystemExit(2)
        if (not is_light and args.cmd != "build-native" and args.threads != 1
                and (args.device == "auto" or args.device.startswith("cuda"))):
            from ._checkpoint import overlap_digest
            with overlap_digest(args.model_dir, parallel_compiler=args.threads is None or args.threads > 2):
                return _run(args, is_light)
        return _run(args, is_light)
    except InputFormatError as exc:
        print(f"parallax: error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    except (OptionalDependencyError, DownloadError) as exc:
        print(f"parallax: error: {exc}", file=sys.stderr)
        raise SystemExit(1)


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
        build_native(args.cxx, args.nvcc, args.cuda_arch, user_cache=args.user_cache)
    elif args.cmd == "makedb":
        if args.fast:
            from .fast_cpu import makedb_aa_only
            makedb_aa_only(args.target_fasta, args.db, block_aa_limit=args.block_aa, quiet=args.quiet)
        else:
            from contextlib import nullcontext
            from .engine import index
            context = nullcontext()
            replicas = ()
            if args.devices:
                from ._device import select
                xp = select(args.devices[0])
                if max(args.devices) >= xp.cuda.device_count():
                    raise ValueError("CUDA device does not exist")
                context = xp.cuda.device(args.devices[0])
                args.device, replicas = "cuda", args.devices[1:]
            with context:
                index(
                    args.target_fasta, args.db, model_dir=args.model_dir, device=args.device,
                    block_aa_limit=args.block_aa, resume=args.resume, quiet=args.quiet,
                    _replicas=replicas,
                )
    elif args.cmd in ("blastx", "blastp", "tblastn", "tblastx"):
        from ._pbx import resolve_pbx_query_fasta
        eff_query, pbx_tmp, pbx_rep = resolve_pbx_query_fasta(
            args.query,
            pbx=getattr(args, "pbx", None),
            db_dir=getattr(args, "db", None) or getattr(args, "query_db", None),
            selection=getattr(args, "pbx_select", "auto"),
            cluster=getattr(args, "pbx_cluster", None),
            top_k=getattr(args, "pbx_top_k", None),
            min_cells=getattr(args, "pbx_min_cells", 1),
        )
        if pbx_rep is not None and not args.quiet:
            print(
                f"[parallax] .pbx query selection ({pbx_rep['selection']}): "
                f"matched {pbx_rep['n_matched']} / {pbx_rep['n_pbx_selected']} IDs "
                f"(scanned {pbx_rep['n_scanned']}, modality={pbx_rep['modality']})",
                file=sys.stderr,
            )
        try:
            _run_search(args, eff_query)
        finally:
            if pbx_tmp is not None:
                pbx_tmp.unlink(missing_ok=True)


def _run_search(args, eff_query: str):
    if args.cmd == "blastx":
        if args.fast:
            from .fast_cpu import fast_search
            fast_search(
                eff_query, args.db, out_tsv=args.out, mode="blastx",
                genetic_code=args.genetic_code, evalue=args.evalue,
                max_target_seqs=args.max_target_seqs, max_hsps=args.max_hsps,
                outfmt=args.outfmt, chunk_size=(args.chunk_nt if args.chunk_nt is not None else DEFAULT_CHUNK_NT),
                threads=args.threads, quiet=args.quiet,
            )
        else:
            from .engine import DEFAULT_STRUCTURAL_CHUNK_NT, search
            search(
                eff_query, args.db, out_tsv=args.out, model_dir=args.model_dir, device=args.device,
                evalue=args.evalue, max_target_seqs=args.max_target_seqs, max_hsps=args.max_hsps,
                genetic_code=args.genetic_code, outfmt=args.outfmt,
                chunk_nt=(args.chunk_nt if args.chunk_nt is not None else DEFAULT_STRUCTURAL_CHUNK_NT),
                num_iterations=args.num_iterations, threads=args.threads,
                return_hits=False, quiet=args.quiet,
            )
    elif args.cmd == "blastp":
        if args.fast:
            from .fast_cpu import fast_search
            fast_search(
                eff_query, args.db, out_tsv=args.out, mode="blastp",
                evalue=args.evalue, max_target_seqs=args.max_target_seqs, max_hsps=args.max_hsps,
                outfmt=args.outfmt, chunk_size=args.chunk_aa,
                threads=args.threads, quiet=args.quiet,
            )
        else:
            from .modes import blastp
            blastp(
                eff_query, args.db, out_tsv=args.out, model_dir=args.model_dir, device=args.device,
                evalue=args.evalue, max_target_seqs=args.max_target_seqs, max_hsps=args.max_hsps,
                outfmt=args.outfmt,
                chunk_aa=DEFAULT_CHUNK_NT // 3 if args.chunk_aa is None else args.chunk_aa,
                num_iterations=args.num_iterations, threads=args.threads,
                return_hits=False, quiet=args.quiet,
            )
    elif args.cmd == "tblastn":
        if args.fast:
            from .fast_cpu import fast_tblastn
            fast_tblastn(
                eff_query, args.subject, out_tsv=args.out, genetic_code=args.genetic_code,
                evalue=args.evalue, max_target_seqs=args.max_target_seqs,
                query_db=args.query_db, outfmt=args.outfmt, threads=args.threads, quiet=args.quiet,
            )
        else:
            from .modes import tblastn
            tblastn(
                eff_query, args.subject, out_tsv=args.out, model_dir=args.model_dir, device=args.device,
                evalue=args.evalue, max_target_seqs=args.max_target_seqs, genetic_code=args.genetic_code,
                query_db=args.query_db, outfmt=args.outfmt, threads=args.threads, quiet=args.quiet,
            )
    elif args.cmd == "tblastx":
        if args.fast:
            from .fast_cpu import fast_tblastx
            fast_tblastx(
                eff_query, args.subject, out_tsv=args.out, genetic_code=args.genetic_code,
                evalue=args.evalue, max_target_seqs=args.max_target_seqs,
                subject_db=args.subject_db, outfmt=args.outfmt, threads=args.threads, quiet=args.quiet,
            )
        else:
            from .modes import tblastx
            tblastx(
                eff_query, args.subject, out_tsv=args.out, model_dir=args.model_dir, device=args.device,
                evalue=args.evalue, max_target_seqs=args.max_target_seqs, genetic_code=args.genetic_code,
                subject_db=args.subject_db, outfmt=args.outfmt, threads=args.threads, quiet=args.quiet,
            )


if __name__ == "__main__":
    main()
