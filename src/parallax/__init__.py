"""PARALLAX: Zero-Tuning Three-Phase Structural-Evolutionary Sequence Alignment."""

import importlib
import os
import sys
from typing import TYPE_CHECKING

# On macOS, importing torch loads PyTorch's bundled libomp.dylib; Numba's default OpenMP
# threading layer can then load a second libomp and abort with OMP Error #15 (SIGABRT).
if sys.platform == "darwin":
    os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

__version__ = "2.1.1"

if TYPE_CHECKING:
    from .engine import ParallaxIndex, ParallaxModels, index, search, calibrate_alp
    from .modes import blastp, tblastn, tblastx
    blastx = search

_ENGINE_EXPORTS = {"ParallaxModels", "ParallaxIndex", "index", "search", "calibrate_alp"}
_MODES_EXPORTS = {"blastp", "tblastn", "tblastx"}
_PBX_EXPORTS = {
    "PbxReader",
    "PbxError",
    "is_pbx_source",
    "read_pbx",
    "load_pbx_query_ids",
    "select_fasta_from_pbx",
    "select_pxdb_from_pbx",
}
_STRUCTURE_EXPORTS = {"StructureIndex", "search_structures", "read_chains"}
_SUBMODULES = {
    "cli", "dp", "engine", "esm3di", "evalue", "modes",
    "fast_cpu", "prefilter", "quantize", "struct3d", "tables", "_defaults", "_download_db", "_native_loader", "_pbx",
}

__all__ = [
    "__version__",
    "ParallaxModels",
    "ParallaxIndex",
    "index",
    "search",
    "blastx",
    "blastp",
    "tblastn",
    "tblastx",
    "calibrate_alp",
    "StructureIndex",
    "search_structures",
    "read_chains",
    "download_db",
    "PbxReader",
    "PbxError",
    "is_pbx_source",
    "read_pbx",
    "load_pbx_query_ids",
    "select_fasta_from_pbx",
    "select_pxdb_from_pbx",
]


def __getattr__(name: str):
    if name in _ENGINE_EXPORTS:
        from . import engine
        val = getattr(engine, name)
        globals()[name] = val
        return val
    if name == "blastx":
        from . import engine
        globals()["blastx"] = engine.search
        return engine.search
    if name in _MODES_EXPORTS:
        from . import modes
        val = getattr(modes, name)
        globals()[name] = val
        return val
    if name in _STRUCTURE_EXPORTS:
        from . import struct3d
        val = getattr(struct3d, name)
        globals()[name] = val
        return val
    if name == "download_db":
        from ._download_db import download_db
        globals()["download_db"] = download_db
        return download_db
    if name in _PBX_EXPORTS:
        from . import _pbx
        val = getattr(_pbx, name)
        globals()[name] = val
        return val
    if name in _SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
