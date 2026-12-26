"""Overlap the structural CLI's mandatory content hash with library imports.

The ticket is scoped to one CLI invocation, not a cache.  Opening a new CLI
always reads the entire checkpoint again.  No tensor framework is imported
here: the sequence-only path and the user's thread settings remain independent.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import os
from pathlib import Path
import threading

DEFAULT_MODEL_NAME = "parallax_prostt5_v11"
_pending = ContextVar("parallax_pending_checkpoint", default=None)
_startup_io = ContextVar("parallax_startup_io", default=None)


def compiler_key():
    """The installed Triton compiler's own cache identity, wherever exported."""
    key = None
    try:
        from triton.runtime import cache
        key = getattr(cache, "triton_key", None)
    except ImportError:
        pass
    if key is None:
        from triton.compiler.compiler import triton_key as key
    return key()


def _warm_compiler():
    # Triton computes this process-local, memoized installation fingerprint
    # before it can use even a perfectly warm compiler cache. Compute the
    # very same key, not a substitute based on version numbers or file dates.
    try:
        compiler_key()
    except Exception:
        pass  # Optional optimization. The regular compiler path still runs.


def prefetch_compiler():
    io = _startup_io.get()
    if io is not None:
        return io.submit(_warm_compiler)


def default_cache_dir() -> Path:
    override = os.environ.get("PARALLAX_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "parallax"


def _identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _digest(path, stop_ev: threading.Event | None = None):
    h = hashlib.sha256()
    with path.open("rb", buffering=0) as f:
        stamp = _identity(os.fstat(f.fileno()))
        # Large I/O tiles limit interpreter contention during concurrent imports.
        chunk = memoryview(bytearray(min(stamp[2], 16 << 20)))
        while (n := f.readinto(chunk)):
            if stop_ev is not None and stop_ev.is_set():
                return None, None
            h.update(chunk[:n])
        if stamp != _identity(os.fstat(f.fileno())):
            raise RuntimeError(f"Checkpoint changed while reading {path}")
    return stamp, h.hexdigest()


@contextmanager
def overlap_digest(model_dir, *, parallel_compiler=False):
    # Only speculate on an already installed regular file.  Resolution, downloads
    # and migration still belong exclusively to engine.resolve_model_dir.
    if model_dir is None:
        model_dir = os.environ.get("PARALLAX_MODEL_DIR") or default_cache_dir() / DEFAULT_MODEL_NAME
    path = Path(model_dir) / "esm3di.pt"
    if not path.is_file():
        yield
        return
    stop_ev = threading.Event()
    with ThreadPoolExecutor(max_workers=2 if parallel_compiler else 1) as io:
        startup = _startup_io.set(io if parallel_compiler else None)
        token = _pending.set((path, io.submit(_digest, path, stop_ev)))
        try:
            yield
        finally:
            stop_ev.set()
            _pending.reset(token)
            _startup_io.reset(startup)


def checked_load(path: Path, fallback, load):
    pending = _pending.get()
    if pending is None or pending[0] != path:
        return fallback(path), load()
    _pending.set(None)  # Single use, even when a command constructs multiple models.
    # Construct the runner while I/O is pending, but return neither object
    # until the file's identity after construction agrees with the full hash.
    before = _identity(path.stat())
    runner = load()
    stamp, digest = pending[1].result()
    if stamp is None or digest is None:
        return fallback(path), runner
    if before != stamp or _identity(path.stat()) != stamp:
        raise RuntimeError(f"Checkpoint replaced during startup: {path}")
    return digest, runner
