"""Shared ABI-checked native library loader for PARALLAX.

Search order for the CPU C++ library (ABI v20):
  1. User-compiled `parallax build-native` binary in `parallax/` (enables local AVX-512 / custom OpenMP).
  2. Precompiled portable binary bundled in the wheel at `parallax/_native/`.

Search order for the CUDA native library (ABI v20, exact float32 DP):
  1. User-compiled `parallax build-native --cuda-arch auto` binary in `parallax/libparallax_cuda.so`.
  2. Precompiled multi-arch static-cudart binary bundled in Linux x86_64 wheels at `parallax/_native/libparallax_cuda.so`.
  3. Cached one-time host JIT build in `~/.cache/parallax/native/` when `nvcc` is available on a CUDA host.
Stale binaries from older releases (mismatched `parallax_native_abi_version`) are safely skipped.
"""

from __future__ import annotations
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

NATIVE_ABI_VERSION = 27
_PKG_DIR = Path(__file__).parent
_CACHED_CPU_LIB: ctypes.CDLL | None = None
_CACHED_CPU_PATH: Path | None = None
_CPU_TRIED = False
_CACHED_CUDA_LIB: ctypes.CDLL | None = None
_CACHED_CUDA_PATH: Path | None = None
_CUDA_TRIED = False


def check_native_abi(lib: ctypes.CDLL, expected: int = NATIVE_ABI_VERSION) -> bool:
    fn = getattr(lib, "parallax_native_abi_version", None)
    if fn is None:
        return False
    fn.restype = ctypes.c_int32
    return int(fn()) == expected


def _csrc_cache_key() -> str:
    """Strict (package_version, csrc_sha256, platform, arch) cache key preventing cross-release shadowing."""
    from . import __version__
    csrc = _PKG_DIR / "csrc"
    h = hashlib.sha256()
    h.update(__version__.encode("utf-8"))
    if csrc.is_dir():
        for p in sorted(csrc.iterdir()):
            if p.is_file() and p.suffix in (".cpp", ".hpp", ".cu", ".cuh"):
                h.update(p.name.encode("utf-8"))
                h.update(p.read_bytes())
    else:
        h.update(b"wheel")
    mach = (platform.machine() or "unknown").lower()
    return f"v{__version__}_{h.hexdigest()[:12]}_{sys.platform}_{mach}"


def candidate_cpu_lib_paths() -> list[Path]:
    names = ("libparallax_fast.dylib", "libparallax_fast.so") if sys.platform == "darwin" else ("libparallax_fast.so",)
    paths: list[Path] = []
    for nm in names:
        paths.append(_PKG_DIR / nm)
    native_dir = _PKG_DIR / "_native"
    for nm in names:
        paths.append(native_dir / nm)
    if native_dir.is_dir():
        for ext in (".dylib", ".so") if sys.platform == "darwin" else (".so",):
            for p in sorted(native_dir.glob(f"libparallax_fast*{ext}")):
                if p not in paths:
                    paths.append(p)
    cache_dir = _native_cache_dir(create=False)
    for nm in names:
        if (cache_dir / nm) not in paths:
            paths.append(cache_dir / nm)
    return paths


def load_native_cpu_lib() -> ctypes.CDLL | None:
    global _CACHED_CPU_LIB, _CACHED_CPU_PATH, _CPU_TRIED
    if _CPU_TRIED:
        return _CACHED_CPU_LIB
    _CPU_TRIED = True
    for p in candidate_cpu_lib_paths():
        if not p.exists():
            continue
        try:
            cand = ctypes.CDLL(str(p))
            if (
                check_native_abi(cand)
                and hasattr(cand, "fsw3_dual_int16_avx512")
                and hasattr(cand, "prefilter_unified_cpp")
                and hasattr(cand, "solve_joint_product_mgf_ya_cpp")
                and hasattr(cand, "fsw3_dual_fp32_scalar_cpp")
                and hasattr(cand, "build_block_seed_csr_cpp")
                and hasattr(cand, "fsw3_tok_v2_dual_score_batch_cpp")
                and hasattr(cand, "fsw3_tok_v2_traceback_batch_cpp")
                and hasattr(cand, "fsw3_tok_v2_trace_box_columns_batch_cpp")
                and hasattr(cand, "compute_tok_self_bias_i8_w_cpp")
                and hasattr(cand, "fsw3_trace_alignment_batch_cpp")
            ):
                _CACHED_CPU_LIB = cand
                _CACHED_CPU_PATH = p
                return cand
        except OSError:
            continue
    return None


def loaded_cpu_lib_path() -> Path | None:
    load_native_cpu_lib()
    return _CACHED_CPU_PATH


def set_native_cpu_threads(threads: int | None) -> None:
    if threads is None or int(threads) <= 0:
        return
    lib = load_native_cpu_lib()
    if lib is not None:
        fn = getattr(lib, "parallax_cpu_set_num_threads", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_int32]
            fn.restype = None
            fn(int(threads))


def _cuda_source_tag() -> str:
    cu_src = _PKG_DIR / "csrc" / "fsw3_dual_cuda.cu"
    if not cu_src.is_file():
        return "nosrc"
    import hashlib
    return hashlib.sha256(cu_src.read_bytes()).hexdigest()[:8]


def _native_cache_dir(create: bool = True) -> Path:
    import tempfile
    key = _csrc_cache_key()
    cands = []
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        cands.append(Path(xdg) / "parallax" / "native" / key)
    try:
        cands.append(Path.home() / ".cache" / "parallax" / "native" / key)
    except RuntimeError:
        pass
    uid = os.getuid() if hasattr(os, "getuid") else 0
    cands.append(Path(tempfile.gettempdir()) / f"parallax-cache-{uid}" / "native" / key)
    if not create:
        for p in cands:
            if p.is_dir():
                return p
        return cands[0]
    for p in cands:
        try:
            if p.is_dir() and os.access(p, os.W_OK):
                return p
            p.mkdir(parents=True, exist_ok=True)
            if os.access(p, os.W_OK):
                return p
        except OSError:
            continue
    return cands[-1]


def _find_nvcc() -> str | None:
    nv = shutil.which("nvcc")
    if nv:
        return nv
    for env_k in ("CUDA_HOME", "CUDA_PATH"):
        v = os.environ.get(env_k)
        if v:
            cand = Path(v) / "bin" / "nvcc"
            if cand.is_file():
                return str(cand)
    # Check nvidia-cuda-nvcc pip package layout inside current Python env
    for sp in sys.path:
        cand = Path(sp) / "nvidia" / "cuda_nvcc" / "bin" / "nvcc"
        if cand.is_file():
            return str(cand)
    return None


def candidate_cuda_lib_paths() -> list[Path]:
    paths: list[Path] = [
        _PKG_DIR / "libparallax_cuda.so",
        _PKG_DIR / "_native" / "libparallax_cuda.so",
    ]
    native_dir = _PKG_DIR / "_native"
    if native_dir.is_dir():
        for p in sorted(native_dir.glob("libparallax_cuda*.so")):
            if p not in paths:
                paths.append(p)
    cache_so = _native_cache_dir(create=False) / "libparallax_cuda.so"
    if cache_so not in paths:
        paths.append(cache_so)
    return paths


def _try_auto_jit_cuda_lib(major: int, minor: int) -> Path | None:
    if os.environ.get("PARALLAX_NO_AUTO_CUDA") == "1":
        return None
    cu_src = _PKG_DIR / "csrc" / "fsw3_dual_cuda.cu"
    if not cu_src.is_file():
        return None
    cache_so = _native_cache_dir() / f"libparallax_cuda_abi{NATIVE_ABI_VERSION}_{_cuda_source_tag()}_sm{major}{minor}.so"
    if cache_so.is_file():
        return cache_so
    nvcc = _find_nvcc()
    if not nvcc:
        return None
    try:
        cache_so.parent.mkdir(parents=True, exist_ok=True)
        tmp_so = cache_so.with_name(f".{cache_so.name}.{os.getpid()}.tmp")
        cmd = [
            nvcc, "-O3", "--fmad=false", "-cudart", "static", "-Xcompiler", "-fPIC", "-shared", "-std=c++17",
            f"-arch=sm_{major}{minor}", str(cu_src), "-o", str(tmp_so),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180, check=False)
        if res.returncode == 0 and tmp_so.is_file():
            os.replace(tmp_so, cache_so)
            return cache_so
        tmp_so.unlink(missing_ok=True)
    except Exception:
        pass
    return None


def load_native_cuda_lib() -> ctypes.CDLL | None:
    global _CACHED_CUDA_LIB, _CACHED_CUDA_PATH, _CUDA_TRIED
    if _CUDA_TRIED:
        return _CACHED_CUDA_LIB
    _CUDA_TRIED = True
    if os.environ.get("PARALLAX_DISABLE_CUDA_NATIVE") == "1":
        return None
    if sys.platform != "linux":
        return None
    try:
        from . import _cuda_runtime as driver
        if driver.raw_device_count() <= 0:
            return None
        card = driver.get_device_properties(0)
        major, minor = card.major, card.minor
    except Exception:
        return None

    cands = candidate_cuda_lib_paths()
    cache_so = _native_cache_dir() / f"libparallax_cuda_abi{NATIVE_ABI_VERSION}_{_cuda_source_tag()}_sm{major}{minor}.so"
    if cache_so.is_file() and cache_so not in cands:
        cands.append(cache_so)

    for p in cands:
        if not p.exists():
            continue
        try:
            cand = ctypes.CDLL(str(p))
            if check_native_abi(cand) and hasattr(cand, "parallax_cuda_fsw3_dual") and hasattr(cand, "parallax_cuda_rms1024_ascending") and hasattr(cand, "parallax_cuda_precompute_tok_v2_wave") and hasattr(cand, "parallax_cuda_mark_query_ranks") and hasattr(cand, "parallax_cuda_mark_query_ranks_prof") and hasattr(cand, "parallax_cuda_prefilter_prof") and hasattr(cand, "parallax_cuda_run_heads"):
                _CACHED_CUDA_LIB = cand
                _CACHED_CUDA_PATH = p
                return cand
        except OSError:
            continue

    jit_p = _try_auto_jit_cuda_lib(major, minor)
    if jit_p is not None and jit_p.is_file():
        try:
            cand = ctypes.CDLL(str(jit_p))
            if check_native_abi(cand) and hasattr(cand, "parallax_cuda_fsw3_dual") and hasattr(cand, "parallax_cuda_rms1024_ascending") and hasattr(cand, "parallax_cuda_precompute_tok_v2_wave") and hasattr(cand, "parallax_cuda_mark_query_ranks") and hasattr(cand, "parallax_cuda_mark_query_ranks_prof") and hasattr(cand, "parallax_cuda_prefilter_prof") and hasattr(cand, "parallax_cuda_run_heads"):
                _CACHED_CUDA_LIB = cand
                _CACHED_CUDA_PATH = jit_p
                return cand
        except OSError:
            pass
    return None


def loaded_cuda_lib_path() -> Path | None:
    load_native_cuda_lib()
    return _CACHED_CUDA_PATH
