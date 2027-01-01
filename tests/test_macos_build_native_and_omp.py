"""Regression tests for macOS ARM64 build_native zero-libomp linkage and NUMBA_THREADING_LAYER guard."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from parallax import cli
from parallax._native_loader import NATIVE_ABI_VERSION


def _setup_fake_pkg(tmp_path: Path) -> Path:
    tmp_pkg = tmp_path / "parallax"
    csrc = tmp_pkg / "csrc"
    csrc.mkdir(parents=True)
    for fname in ("parallax_fast.cpp", "host_arrays.cpp", "parallax_seqcpu.cpp"):
        (csrc / fname).write_text("// stub\n", encoding="utf-8")
    return tmp_pkg


def test_build_native_darwin_arm64_omits_libomp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """On macOS ARM64, build_native must never link OpenMP/libomp for any native C++ library."""
    assert not hasattr(cli, "_find_macos_libomp")
    tmp_pkg = _setup_fake_pkg(tmp_path)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/clang++" if name == "clang++" else None)

    recorded: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        args = [str(x) for x in cmd]
        recorded.append(args)
        if "-o" in args:
            Path(args[args.index("-o") + 1]).write_bytes(b"stub")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    cli.build_native(nvcc="__nonexistent__", pkg_dir=tmp_pkg)

    # 3 libraries x (compile + link) = 6 subprocess calls
    assert len(recorded) == 6
    compile_cmds = recorded[0::2]
    link_cmds = recorded[1::2]

    for c_cmd in compile_cmds:
        assert "-c" in c_cmd
        assert "-ffp-contract=off" in c_cmd
        assert "-mcpu=native" in c_cmd
        assert "-fopenmp" not in c_cmd
        assert "-Xpreprocessor" not in c_cmd
        assert not any("libomp" in arg.lower() for arg in c_cmd)

    built_names = [Path(l_cmd[l_cmd.index("-o") + 1]).name for l_cmd in link_cmds]
    assert built_names == [
        "libparallax_fast.dylib",
        "libparallax_arrays.dylib",
        "libparallax_seqcpu.dylib",
    ]
    for l_cmd in link_cmds:
        assert "-shared" in l_cmd
        assert "-lomp" not in l_cmd
        assert "-fopenmp" not in l_cmd
        assert not any("libomp" in arg.lower() for arg in l_cmd)

    assert not list(tmp_pkg.glob("*.o"))


def test_build_native_linux_x86_64_keeps_openmp_and_no_fma(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """On Linux x86_64, build_native must keep -fopenmp and -ffp-contract=off for all C++ libraries."""
    tmp_pkg = _setup_fake_pkg(tmp_path)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/g++" if name == "g++" else None)

    recorded: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        args = [str(x) for x in cmd]
        recorded.append(args)
        if "-o" in args:
            Path(args[args.index("-o") + 1]).write_bytes(b"stub")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    cli.build_native(nvcc="__nonexistent__", pkg_dir=tmp_pkg)

    assert len(recorded) == 6
    for c_cmd in recorded[0::2]:
        assert "-ffp-contract=off" in c_cmd
        assert "-fopenmp" in c_cmd
        assert "-march=native" in c_cmd
    for l_cmd in recorded[1::2]:
        assert "-shared" in l_cmd
        assert "-fopenmp" in l_cmd or any("libgomp" in arg for arg in l_cmd)
    assert not list(tmp_pkg.glob("*.o"))


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
def test_macos_build_native_integration_no_libomp_and_torch_coexistence(tmp_path: Path):
    """Real macOS build_native must produce zero-libomp dylibs that coexist safely with torch."""
    real_pkg_dir = Path(cli.__file__).resolve().parent
    tmp_pkg = tmp_path / "parallax"
    tmp_pkg.mkdir()
    (tmp_pkg / "csrc").symlink_to(real_pkg_dir / "csrc")

    cli.build_native(nvcc="__nonexistent__", pkg_dir=tmp_pkg)

    built_fast = tmp_pkg / "libparallax_fast.dylib"
    built_arrays = tmp_pkg / "libparallax_arrays.dylib"
    built_seq = tmp_pkg / "libparallax_seqcpu.dylib"
    for dylib in (built_fast, built_arrays, built_seq):
        assert dylib.is_file(), f"Missing built library: {dylib}"
        otool = subprocess.run(["otool", "-L", str(dylib)], capture_output=True, text=True, check=True)
        assert "libomp" not in otool.stdout.lower(), f"Unexpected libomp dependency in {dylib}:\n{otool.stdout}"
    assert not list(tmp_pkg.glob("*.o"))

    if importlib.util.find_spec("torch") is None:
        return

    # Fresh subprocess loading torch (CPU matmul initializes torch's bundled libomp.dylib)
    # + all 3 built dylibs + executing multi-threaded fsw3_dual_fp32_scalar_cpp must exit 0.
    sub_code = f"""
import ctypes
import numpy as np
import torch

a = torch.randn(32, 32)
b = torch.mm(a, a.T)
assert torch.isfinite(b).all()

lib_fast = ctypes.CDLL({str(built_fast)!r})
lib_arrays = ctypes.CDLL({str(built_arrays)!r})
lib_seq = ctypes.CDLL({str(built_seq)!r})

lib_fast.parallax_native_abi_version.restype = ctypes.c_int32
assert int(lib_fast.parallax_native_abi_version()) == {NATIVE_ABI_VERSION}
lib_arrays.parallax_arrays_abi_version.restype = ctypes.c_int32
assert int(lib_arrays.parallax_arrays_abi_version()) >= 7
lib_seq.parallax_seqcpu_abi_version.restype = ctypes.c_int32
assert int(lib_seq.parallax_seqcpu_abi_version()) >= 11

lib_fast.fsw3_dual_fp32_scalar_cpp.argtypes = [
    ctypes.c_int32,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
rng = np.random.default_rng(7)
P, Lq, Lt = 64, 36, 30
pq = np.arange(P, dtype=np.int32)
pt = np.arange(P, dtype=np.int32)
po = np.zeros(P, dtype=np.int32)
pl = np.full(P, Lq, dtype=np.int32)
q_off = np.arange(P + 1, dtype=np.int64) * Lq
t_off = np.arange(P + 1, dtype=np.int64) * Lt
q_aa = rng.integers(0, 20, size=P * Lq, dtype=np.uint8)
q_3di = rng.integers(0, 20, size=P * Lq, dtype=np.uint8)
q_alpha = rng.uniform(0.2, 0.8, size=P * Lq).astype(np.float32)
q_bias = rng.uniform(0.0, 0.5, size=P * Lq).astype(np.float32)
t_aa = rng.integers(0, 20, size=P * Lt, dtype=np.uint8)
t_3di = rng.integers(0, 20, size=P * Lt, dtype=np.uint8)
t_rvq = rng.integers(0, 65536, size=P * Lt, dtype=np.uint16)
t_bias = rng.integers(0, 40, size=P * Lt, dtype=np.uint8)
rvq_cb = rng.normal(0.0, 0.3, size=(64, 20)).astype(np.float32)
b62 = rng.normal(0.3, 1.4, size=(20, 20)).astype(np.float32)
m3di = rng.normal(0.3, 1.4, size=(20, 20)).astype(np.float32)
out_e = np.empty(P, dtype=np.float32)
out_j = np.empty(P, dtype=np.float32)
lib_fast.fsw3_dual_fp32_scalar_cpp(
    P, pq.ctypes.data, pt.ctypes.data, po.ctypes.data, pl.ctypes.data,
    q_off.ctypes.data, q_aa.ctypes.data, q_3di.ctypes.data, q_alpha.ctypes.data, q_bias.ctypes.data,
    t_off.ctypes.data, t_aa.ctypes.data, t_3di.ctypes.data, t_rvq.ctypes.data, t_bias.ctypes.data,
    rvq_cb.ctypes.data, b62.ctypes.data, m3di.ctypes.data,
    3.5, 0.4, 4.5, -2.0,
    3.5, 0.4, 4.5,
    0, 1, 3, 0, out_e.ctypes.data, out_j.ctypes.data,
)
assert np.all(np.isfinite(out_e)) and np.all(np.isfinite(out_j))
assert np.any(out_e > 0.0) and np.any(out_j > 0.0)
print("OK")
"""
    env = {k: v for k, v in os.environ.items() if k != "NUMBA_THREADING_LAYER"}
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["VECLIB_MAXIMUM_THREADS"] = "2"
    proc = subprocess.run([sys.executable, "-c", sub_code], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, f"Subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stdout.strip() == "OK"
    assert "OMP: Error" not in proc.stderr


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
@pytest.mark.parametrize(
    ("initial_env", "expected"),
    [
        (None, "workqueue"),
        ("", "workqueue"),
        ("tbb", "tbb"),
    ],
)
def test_macos_numba_threading_layer_guard_subprocess(initial_env: str | None, expected: str):
    """Importing parallax on macOS must default unset/empty NUMBA_THREADING_LAYER to workqueue while preserving non-empty values."""
    env = {k: v for k, v in os.environ.items() if k != "NUMBA_THREADING_LAYER"}
    if initial_env is not None:
        env["NUMBA_THREADING_LAYER"] = initial_env

    check_numba = (
        "import importlib.util\n"
        "if importlib.util.find_spec('numba') is not None:\n"
        "    import numba\n"
        "    assert numba.config.THREADING_LAYER == 'workqueue'\n"
        if expected == "workqueue"
        else ""
    )
    code = (
        "import os, parallax\n"
        f"{check_numba}"
        "print(os.environ.get('NUMBA_THREADING_LAYER', '<UNSET>'))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert proc.stdout.strip() == expected
