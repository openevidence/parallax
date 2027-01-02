"""Setuptools build script compiling portable C++ (and multi-arch static-cudart CUDA on Linux x86_64) native libraries into parallax/_native/."""

from __future__ import annotations
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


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
    for sp in sys.path:
        cand = Path(sp) / "nvidia" / "cuda_nvcc" / "bin" / "nvcc"
        if cand.is_file():
            return str(cand)
    return None


_PLAIN_LIBRARIES = ("parallax._native.libparallax_fast", "parallax._native.libparallax_arrays", "parallax._native.libparallax_seqcpu", "parallax._native.libparallax_struct3d")


class ParallaxBuildExt(build_ext):
    """Compile parallax_fast.cpp (and optionally multi-arch static-cudart fsw3_dual_cuda.cu) as plain C-ABI shared libraries."""

    def get_ext_filename(self, fullname: str) -> str:
        norm = fullname.replace("\\", "/").replace(".", "/")
        if norm.replace("/", ".") in _PLAIN_LIBRARIES:
            suffix = ".dylib" if sys.platform == "darwin" else ".so"
            return os.path.join("parallax", "_native", norm.rsplit("/", 1)[-1] + suffix)
        return super().get_ext_filename(fullname)

    def get_ext_fullpath(self, ext_name: str) -> str:
        if ext_name in _PLAIN_LIBRARIES:
            base = self.build_lib
            if self.inplace:
                base = self.get_finalized_command("build_py").get_package_dir("parallax._native")
                suffix = ".dylib" if sys.platform == "darwin" else ".so"
                return os.path.join(base, ext_name.rsplit(".", 1)[-1] + suffix)
            return os.path.join(base, self.get_ext_filename(ext_name))
        return super().get_ext_fullpath(ext_name)

    def get_export_symbols(self, ext):
        if ext.name in _PLAIN_LIBRARIES:
            return []
        return super().get_export_symbols(ext)

    def run(self):
        super().run()
        self._maybe_build_cuda_lib()

    def _maybe_build_cuda_lib(self):
        if sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
            return
        if os.environ.get("PARALLAX_SKIP_CUDA_BUILD") == "1":
            return
        require_cuda = os.environ.get("PARALLAX_REQUIRE_CUDA") == "1"
        nvcc = _find_nvcc()
        if not nvcc:
            if require_cuda:
                raise RuntimeError("PARALLAX_REQUIRE_CUDA=1 but nvcc was not found")
            return
        cu_src = Path(__file__).parent / "src" / "parallax" / "csrc" / "fsw3_dual_cuda.cu"
        if not cu_src.is_file():
            return
        base = self.build_lib if not self.inplace else self.get_finalized_command("build_py").get_package_dir("parallax._native")
        out_so = Path(base) / ("parallax/_native/libparallax_cuda.so" if not self.inplace else "libparallax_cuda.so")
        out_so.parent.mkdir(parents=True, exist_ok=True)
        include_flags = []
        cmd = [
            nvcc, "-O3", "--fmad=false", "-cudart", "static", "-Xcompiler", "-fPIC", "-shared", "-Xlinker", "-s", "-std=c++17",
            "-gencode", "arch=compute_75,code=sm_75",
            "-gencode", "arch=compute_80,code=sm_80",
            "-gencode", "arch=compute_86,code=sm_86",
            "-gencode", "arch=compute_89,code=sm_89",
            "-gencode", "arch=compute_90,code=sm_90",
            "-gencode", "arch=compute_80,code=compute_80",
            str(cu_src), "-o", str(out_so),
        ]
        for sp in sys.path:
            inc = Path(sp) / "nvidia" / "cuda_runtime" / "include"
            lib = Path(sp) / "nvidia" / "cuda_runtime" / "lib"
            if inc.is_dir():
                cmd.insert(1, f"-I{inc}")
                include_flags.append(f"-I{inc}")
            if lib.is_dir():
                cmd.insert(1, f"-L{lib}")
        try:
            subprocess.check_call(cmd)
        except Exception:
            if require_cuda:
                raise
            return
        # Keep the framework-backed CUDA library available on toolchains
        # that lack warp-group matrix or tensor-map support.
        import runpy
        builder = runpy.run_path(str(cu_src.parents[1] / "_cuda_build.py"))["build_image"]
        try:
            builder(nvcc, cu_src.with_name("encoder.cu"), out_so.with_name("encoder.fatbin"), include_flags)
        except subprocess.CalledProcessError:
            if require_cuda:
                raise
            self.warn("Native encoder unavailable; retaining the framework GPU backend")

    def build_extension(self, ext):
        require_native = (
            os.environ.get("CIBUILDWHEEL") == "1"
            or os.environ.get("PARALLAX_REQUIRE_NATIVE") == "1"
        )
        try:
            super().build_extension(ext)
        except Exception as exc:
            if require_native:
                raise
            print(
                f"[parallax] Warning: native C++ extension build skipped ({exc}); "
                "install parallax-align[numba] for the portable structural fallback, or run `parallax build-native`."
            )
            self._skipped_exts = getattr(self, "_skipped_exts", set()) | {ext.name}

    def copy_extensions_to_source(self):
        skipped = getattr(self, "_skipped_exts", set())
        if skipped:
            orig = self.extensions
            self.extensions = [e for e in orig if e.name not in skipped]
            try:
                super().copy_extensions_to_source()
            finally:
                self.extensions = orig
        else:
            super().copy_extensions_to_source()


def _make_extensions() -> list[Extension]:
    if sys.platform == "win32":
        return []
    if sys.platform == "darwin":
        compile_args = ["-O3", "-ffp-contract=off", "-fPIC", "-std=c++17"]
        link_args: list[str] = []
    else:
        compile_args = ["-O3", "-ffp-contract=off", "-fPIC", "-fopenmp", "-std=c++17"]
        # -s omits the symbol and debug tables; the exported dynamic symbols stay.
        link_args = ["-fopenmp", "-Wl,-s"]
    return [
        Extension(
            name="parallax._native.libparallax_fast",
            sources=["src/parallax/csrc/parallax_fast.cpp"],
            language="c++",
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        ),
        Extension(
            name="parallax._native.libparallax_arrays",
            sources=["src/parallax/csrc/host_arrays.cpp"],
            depends=["src/parallax/csrc/aa_dependence.hpp"],
            language="c++",
            extra_compile_args=compile_args + ["-fno-fast-math", "-ffp-contract=off"],
            extra_link_args=link_args,
        ),
        Extension(
            name="parallax._native.libparallax_seqcpu",
            sources=["src/parallax/csrc/parallax_seqcpu.cpp"],
            depends=["src/parallax/csrc/aa_dependence.hpp"],
            language="c++",
            extra_compile_args=compile_args + ["-fno-fast-math", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror"] + (["-Wno-unknown-pragmas"] if sys.platform == "darwin" else []),
            extra_link_args=link_args,
        ),
        Extension(
            name="parallax._native.libparallax_struct3d",
            sources=["src/parallax/csrc/parallax_struct3d.cpp"],
            depends=[str(p) for p in sorted(Path("src/parallax/csrc").glob("structure_*.hpp"))],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fPIC", "-ffp-contract=off", "-Wall", "-Wextra"] + ([] if sys.platform == "darwin" else ["-pthread"]),
            extra_link_args=[] if sys.platform == "darwin" else ["-pthread", "-Wl,-s"],
        ),
    ]


setup(
    ext_modules=_make_extensions(),
    cmdclass={"build_ext": ParallaxBuildExt},
)
