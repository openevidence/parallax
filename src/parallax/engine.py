"""PARALLAX v0.8 Core Engine: Block-Sharded mmap Index, Streaming Queries, Transient Seeding,
PQ-60 Embeddings, Cross-Window Collinear Chaining, and Unified Zero-Tuning Search.

One continuous mathematical pipeline scales from 10 sequences to 65M+ UniRef50 / 500M+ NCBI nr
and 100M+ metagenomic reads in bounded RAM (<= 64 GB):
  1. Block-sharded mmap .pxdb v2 (5 B/res hot DP store + 60 B/target PQ-60 embeddings; ZERO
     persistent 36 B/res CSR on disk -> 8x smaller on disk; backward-compatible with v1 .pxdb).
  2. Resumable streaming `index()` writing atomic blocks as encoded.
  3. Transient parallel C++ per-block seed builder with DB-scaled seed weight w(N) and uint32
     target positions (zero 65,535-AA truncation, zero posting-cap blackout on large databases).
  4. Streaming chunked query reader/writer (FASTA/FASTQ/.gz/stdin -> TSV/.gz/stdout, O(1) RAM).
  5. Cross-window collinear HSP chaining + multi-HSP emission (eliminates 350-AA length ceiling).
  6. Per-window Layer-3 reverse-target null & per-window Bartlett tau_LR + clamp-free renewal
     Altschul-Gish edge correction + self-stopping adaptive DP candidate budget.
"""

from __future__ import annotations
from contextlib import nullcontext
from ._device import select, backend, driver, fetch as to_host, send as to_device
import gc
import gzip
import hashlib
import http.client
import importlib.util
import inspect
import io
import json
import math
import os
import shutil
import zipfile
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Iterator

from . import _stream, _compact
from ._host_arrays import NameColumn
import numpy as np

from ._defaults import DEFAULT_BLOCK_AA_LIMIT, DEFAULT_CHUNK_NT
from ._errors import DownloadError, OptionalDependencyError, STRUCTURAL_BACKEND_HINT, missing_structural_backend
from ._checkpoint import DEFAULT_MODEL_NAME, default_cache_dir, checked_load
from ._execution import QueryColumns, query_span, _WINDOW, selected_arrays, _drop, missing_bias, background, _release_dp_if_vram_tight
from . import _canonical_index
from ._topk import BlockTopK
from .tables import (
    H_3DI_SHANNON,
    UNK_IDX,
    STOP_IDX, rvq_conf_scale_lut,
    BLOSUM62_KL_NATS, PROF_3DI_SCALE,
    AA_ALPHABET, AA_BG_PROBS, BLOSUM62_NATS, MAT3DI_NATS,
    CALIBRATED_W_3DI_MAX, CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS,
    CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_FS_J, CALIBRATED_STOP_PEN,
    protein_to_aa_idx, get_codon_table,
)
from .quantize import (
    PQ_TILE, RVQ_TILE, pq_workspace,
    encode_rvq_4x16, encode_rvq_4x16_tensor, fit_pq60, encode_pq60, pq60_topk_cosine, pq60_topk_windows_cosine, pq_m_for_dim,
)
from ._tok_manifold import UniversalTokenManifold, load_default_token_manifold, load_legacy_token_manifold
from ._fold_manifold import (
    UNIV_FOLD_FILENAME, UniversalFoldManifold, fit_universal_fold_calibration_end_to_end,
    harmonic_upper_bound, merge_corroborated_channel,
)
# FastESM3DiRunner is imported lazily via _encoder_type / __getattr__ so native CUDA runs with torch_imported=False.
from .prefilter import (
    choose_block_seed_params,
    count_block_seed_df,
    AA_TO_M11, N_M11_6, N_3DI_5,
    choose_block_seed_params, build_block_seed_csr, build_block_seed_csr_cuda,
    count_ext_block_seed_level, _make_ext_id_map, wrap_ext_seed_df,
    prefilter_unified_fast, prefilter_unified_cuda, _HAS_CUDA_PREF,
)
from .dp import (
    _TCONF_SQRT_LUT,
    fsw3_dual_score_batch_cpu, set_rvq_conf_lut,
    _CPU_DP_IS_INT16, fsw3_dual_score_batch_cuda,
    fsw3_traceback_batch_fast, fsw3_traceback_batch_cuda, fsw3_trace_alignment_batch_fast, fsw3_trace_box_columns_batch_fast, fsw3_trace_box_columns_batch_cuda, _CUDA_LIB, derive_3di_ka_equilibrium,
)
from ._native_loader import set_native_cpu_threads
from ._outfmt import (
    A3MStreamWriter,
    DEFAULT_OUTFMT_COLS,
    InputFormatError,
    SUPPORTED_OUTFMT_COLS,
    attach_alignment_fields,
    build_blastx_a3m_blocks,
    format_hit_line,
    is_a3m_outfmt,
    iter_sequences_strict,
    iter_sequences_with_titles_strict,
    needs_alignment_cols,
    needs_score_col,
    open_text_in as _outfmt_open_text_in,
    open_text_out as _outfmt_open_text_out,
    parse_outfmt,
    populate_union_qcovs,
    raw_nats_to_halfbits,
    sanitize_tsv_text,
)
from .evalue import (
    EValueCalibrator, BLOSUM62_REL_ENTROPY_NATS, JOINT_REL_ENTROPY_NATS, _compute_analytical_joint_entropy,
    edge_corrected_area, compute_evo_prescreen_lam_need, prescreen_evo_mgf_survivors, set_mgf_rvq_conf_lut, solve_yu_altschul_batch_fast, solve_joint_product_mgf_ya_fast, solve_yu_altschul_batch_cuda, solve_joint_product_mgf_ya_cuda, _mgf_root_20x20_exact,
    clamped_exp_evalue, compute_tblastx_areas,
)
from ._host_arrays import (
    dna_to_2strand_codons, compute_3di_comp_bias_cpu, compute_target_3di_bias_u8,
    compute_tau_batch_cpu, compute_tau_pairs_cpu, compute_pair_areas_batch_numba,
    score_survivors_batch_numba,
)

# Pure-MIT pretrained weights archive (weights unchanged from v0.9.0; v0.10.0 calibration is bundled in _data/)
DEFAULT_MODEL_URL = (
    "https://github.com/openevidence/parallax/releases/download/v0.11.0/"
    "parallax_prostt5_v11.tar.gz"
)
DEFAULT_MODEL_SHA256 = "3e3fd61037f6473d33578d2b0134d72397905490d16aec34fbe2b31306973cff"
SCORING_VERSION = 11
T_BIAS_MODEL_ID = "ka_pi0_v1"
VERSIONED_ALP_FILENAME = "alp_dual_v12.json"
_BUNDLED_ALP_PATH = Path(__file__).resolve().parent / "_data" / VERSIONED_ALP_FILENAME
_BUNDLED_FOLD_PATH = Path(__file__).resolve().parent / "_data" / UNIV_FOLD_FILENAME
UNIV_FOLD_MID_FILENAME = "univ_pq_fr_mid12_v1.npz"
_BUNDLED_FOLD_MID_PATH = Path(__file__).resolve().parent / "_data" / UNIV_FOLD_MID_FILENAME


def resolve_uniform_tok_manifold_id(blocks, manifest_tok_id: str = "") -> str:
    """Return the uniform token-manifold format_id across `blocks`, or '' if absent/inconsistent."""
    if not blocks or not all(getattr(b, "has_tok_store", False) for b in blocks):
        return ""
    man_id = str(manifest_tok_id or "")
    eff_ids: set[str] = set()
    for b in blocks:
        raw_b = str(getattr(b, "_raw_bmeta_tok_id", "") or "")
        has_bm = bool(getattr(b, "_has_bmeta_file", False))
        if raw_b:
            eff_ids.add(raw_b)
        elif (not has_bm) and man_id and (not hasattr(b, "tok_manifold_id") or getattr(b, "tok_manifold_id", "") in ("", "univ_tok_p3_v2", man_id)):
            b_explicit = str(getattr(b, "tok_manifold_id", "") or "")
            if b_explicit and b_explicit != "univ_tok_p3_v2" and b_explicit != man_id:
                eff_ids.add(b_explicit)
            elif getattr(b, "is_dual_depth_tok", False) and man_id != "univ_tok_dual_v3":
                eff_ids.add("univ_tok_dual_v3")
            else:
                eff_ids.add(man_id)
        else:
            b_id = str(getattr(b, "tok_manifold_id", "") or "")
            if b_id:
                eff_ids.add(b_id)
            else:
                eff_ids.add("univ_tok_dual_v3" if getattr(b, "is_dual_depth_tok", False) else "univ_tok_p3_v2")
    if len(eff_ids) != 1:
        return ""
    uid = next(iter(eff_ids))
    if man_id and uid != man_id:
        return ""
    return uid


def tok_manifold_for_index(models, idx=None) -> UniversalTokenManifold | None:
    tm = getattr(models, "tok_manifold", None)
    if tm is None or idx is None or not getattr(tm, "is_dual_depth", False):
        return tm
    if getattr(idx, "has_dual_depth_tok", False):
        return tm
    return getattr(models, "tok_manifold_legacy", None)

# Uniform tiling & retrieval constants (identical across all query lengths and DB sizes)
WINDOW_SIZE_NT = 1050
DEFAULT_STRUCTURAL_CHUNK_NT = 3_000_000
WINDOW_STEP_NT = 525
SPARSE_TOP_K = 128
MIN_UNGAPPED_SCORE = 4.2

# Outfmt schema, parse_outfmt, and format_hit_line are unified in parallax._outfmt.


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_KNOWN_MODEL_FILES = (
    "esm3di.pt",
    "config.json",
    "codebooks.npz",
    "t5_config.json",
    "alp_dual_v11.json",
    "alp_dual_v12.json",
    "univ_pq_fr_v12.npz",
    "univ_pq_fr_mid12_v1.npz",
    "univ_tok_dual_v3.npz",
    "LICENSE_PROSTT5.txt",
)


def _safe_extract_model_tar(tf: tarfile.TarFile, stage: Path) -> None:
    """Safely extract model archive into `stage`, rejecting path traversal and links on all Python versions."""
    stage_res = stage.resolve()
    members = tf.getmembers()
    for m in members:
        name = m.name
        if not name or "\x00" in name:
            raise ValueError(f"Unsafe archive member name: {name!r}")
        if name.startswith(("/", "\\")) or (len(name) >= 2 and name[1] == ":" and name[0].isalpha()):
            raise ValueError(f"Absolute path rejected in model archive: {name!r}")
        if m.issym() or m.islnk():
            raise ValueError(f"Symlink/hardlink rejected in model archive: {name!r}")
        if not (m.isfile() or m.isdir()):
            raise ValueError(f"Unsupported special entry rejected in model archive: {name!r}")
        norm_parts = [p for p in name.replace("\\", "/").split("/") if p and p != "."]
        if any(p == ".." for p in norm_parts):
            raise ValueError(f"Path traversal rejected in model archive: {name!r}")
        dest = (stage_res / "/".join(norm_parts)).resolve() if norm_parts else stage_res
        try:
            dest.relative_to(stage_res)
        except ValueError as exc:
            raise ValueError(f"Archive member escapes staging directory: {name!r}") from exc
    try:
        tf.extractall(stage, filter="data")
    except TypeError:
        tf.extractall(stage)


def resolve_model_dir(model_dir: str | Path | None = None, quiet: bool = False) -> Path:
    if model_dir is not None:
        p = Path(model_dir)
        if not (p / "esm3di.pt").exists():
            raise FileNotFoundError(f"Model weights not found at {p / 'esm3di.pt'}")
        return p

    def _stage_bundled_alp(mdir: Path) -> Path:
        for fn, src_p in ((VERSIONED_ALP_FILENAME, _BUNDLED_ALP_PATH), (UNIV_FOLD_FILENAME, _BUNDLED_FOLD_PATH), (UNIV_FOLD_MID_FILENAME, _BUNDLED_FOLD_MID_PATH)):
            dst = mdir / fn
            if not dst.exists() and src_p.is_file():
                try:
                    tmp = mdir / f".{fn}.{os.getpid()}.tmp"
                    shutil.copy2(src_p, tmp)
                    os.replace(tmp, dst)
                except OSError:
                    pass
        return mdir

    env_dir = os.environ.get("PARALLAX_MODEL_DIR")
    if env_dir and (Path(env_dir) / "esm3di.pt").exists():
        return _stage_bundled_alp(Path(env_dir))

    cache_model = default_cache_dir() / DEFAULT_MODEL_NAME
    if (cache_model / "esm3di.pt").exists():
        return _stage_bundled_alp(cache_model)

    # Recover prior 0.11.0-0.12.0 loose extraction in cache_model.parent without re-downloading ~1.13 GiB.
    # Small files move first and esm3di.pt (the completion marker) moves last, so readers never see
    # a half-filled model directory, an interrupted migration resumes on the next call, and concurrent
    # processes converge cleanly (each rename is atomic; a file moved by a peer is skipped).
    parent = cache_model.parent
    loose_small = ("config.json", "codebooks.npz", "t5_config.json")
    if (parent / "esm3di.pt").is_file() and all(
        (parent / fn).is_file() or (cache_model / fn).is_file() for fn in loose_small
    ):
        try:
            cache_model.mkdir(parents=True, exist_ok=True)
        except OSError:
            if all((parent / fn).is_file() for fn in loose_small):
                return _stage_bundled_alp(parent)
            raise
        try:
            for fn in [f for f in _KNOWN_MODEL_FILES if f != "esm3di.pt"] + ["esm3di.pt"]:
                if not (cache_model / fn).exists():
                    try:
                        os.replace(parent / fn, cache_model / fn)
                    except FileNotFoundError:
                        pass
        except OSError:
            if all((parent / fn).is_file() for fn in ("esm3di.pt",) + loose_small):
                return _stage_bundled_alp(parent)
    if (cache_model / "esm3di.pt").is_file():
        return _stage_bundled_alp(cache_model)

    parent.mkdir(parents=True, exist_ok=True)
    fd, tar_name = tempfile.mkstemp(prefix=f".{DEFAULT_MODEL_NAME}.", suffix=".tar.gz", dir=parent)
    os.close(fd)
    tar_path = Path(tar_name)
    stage: Path | None = None
    try:
        if not quiet:
            print(f"[parallax] Downloading pretrained MIT weights to {cache_model} ...", file=sys.stderr, flush=True)
        try:
            urllib.request.urlretrieve(DEFAULT_MODEL_URL, tar_path)
        except (OSError, http.client.HTTPException) as exc:
            raise DownloadError(
                f"Could not download the pretrained ProstT5 weights ({exc}).\n"
                f"  Source: {DEFAULT_MODEL_URL}\n"
                f"  Cache:  {cache_model}\n"
                "On a machine without internet access, unpack that archive elsewhere and pass "
                "--model-dir <folder with esm3di.pt> or set PARALLAX_MODEL_DIR to it. "
                "Or pass --fast for pure-CPU sequence search, which needs no weights."
            ) from exc
        if DEFAULT_MODEL_SHA256:
            got = _sha256_file(tar_path)
            if got != DEFAULT_MODEL_SHA256:
                raise RuntimeError(f"SHA-256 mismatch for downloaded model archive: expected {DEFAULT_MODEL_SHA256}, got {got}")
        stage = Path(tempfile.mkdtemp(prefix=f".{DEFAULT_MODEL_NAME}.tmp.", dir=parent))
        with tarfile.open(tar_path, "r:gz") as tf:
            _safe_extract_model_tar(tf, stage)

        # Detect model root inside stage: flat archive (stage/esm3di.pt) OR single nested subdir (stage/<sub>/esm3di.pt)
        src_root: Path | None = None
        if (stage / "esm3di.pt").is_file():
            src_root = stage
        else:
            for sub in sorted(stage.iterdir()):
                if sub.is_dir() and (sub / "esm3di.pt").is_file():
                    src_root = sub
                    break
        if src_root is None:
            raise FileNotFoundError(f"Extracted archive did not contain esm3di.pt under {stage}")

        try:
            os.replace(src_root, cache_model)
        except OSError:
            if not (cache_model / "esm3di.pt").is_file():
                # cache_model already exists non-empty without weights: populate in place, weights last.
                cache_model.mkdir(parents=True, exist_ok=True)
                names = sorted(p.name for p in src_root.iterdir() if p.is_file())
                for fn in [n for n in names if n != "esm3di.pt"] + ["esm3di.pt"]:
                    if (src_root / fn).is_file():
                        try:
                            os.replace(src_root / fn, cache_model / fn)
                        except FileNotFoundError:
                            pass
    finally:
        tar_path.unlink(missing_ok=True)
        if stage is not None and stage.exists():
            shutil.rmtree(stage, ignore_errors=True)

    if (cache_model / "esm3di.pt").is_file():
        return _stage_bundled_alp(cache_model)
    raise FileNotFoundError(f"Extracted archive did not contain esm3di.pt under {cache_model}")

def _open_text_in(path: str | Path):
    return _outfmt_open_text_in(path)


def _open_text_out(path: str | Path):
    return _outfmt_open_text_out(path)


def iter_sequences_with_titles(path: str | Path) -> Iterator[tuple[str, str, str]]:
    """Streaming O(1)-RAM reader yielding `(seqid, seq, full_title)` with magic-byte gzip detection."""
    yield from iter_sequences_with_titles_strict(path)


def iter_sequences(path: str | Path) -> Iterator[tuple[str, str]]:
    """Streaming O(1)-RAM reader for FASTA/FASTQ (plain, .gz/.bgz, FIFO, or stdin '-')."""
    yield from iter_sequences_strict(path)


_DEFAULT_ITER_SEQUENCES = iter_sequences
_DEFAULT_ITER_CANONICAL_BLOCKS = _canonical_index.iter_canonical_target_blocks


def read_sequences(path: str | Path) -> list[tuple[str, str]]:
    """Read all sequences from FASTA/FASTQ (plain, .gz, or '-') into a list."""
    return list(iter_sequences(path))


_CHUNK_SEQS = 50_000


def iter_sequence_chunks(
    path: str | Path, max_chunk_nt: int = DEFAULT_CHUNK_NT, max_chunk_seqs: int = _CHUNK_SEQS,
) -> Iterator[list[tuple[str, str]]]:
    """Yield bounded-memory chunks of (name, seq) from a FASTA/FASTQ stream."""
    for chunk, _ in _sequence_chunks(path, max_chunk_nt, max_chunk_seqs):
        yield chunk


def _sequence_chunks(path, max_chunk_nt, max_chunk_seqs=_CHUNK_SEQS):
    # No lookahead: only a trailing partial chunk has observed end of input.
    # A full chunk must stream immediately, even if it happens to be last.
    chunk: list[tuple[str, str]] = []
    acc_len = 0
    for rec in iter_sequences(path):
        chunk.append(rec)
        acc_len += len(rec[1])
        if acc_len >= max_chunk_nt or len(chunk) >= max_chunk_seqs:
            yield chunk, False
            chunk = []
            acc_len = 0
    if chunk:
        yield chunk, True


def _resolve_device(device: str | None) -> str:
    xp = select(device)
    if device is None or device == "auto":
        return "cuda" if xp.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not xp.cuda.is_available():
        return "cpu"
    return device


def __getattr__(name):
    if name == 'FastESM3DiRunner':
        from .esm3di import FastESM3DiRunner
        return FastESM3DiRunner
    if name == 'torch':
        import torch
        return torch
    raise AttributeError(name)


def _require_structural_backend(device):
    """Report a missing PyTorch before downloading weights, not after."""
    if driver.enabled(device) and _CUDA_LIB is not None:
        return
    for package in ("torch", "transformers"):
        present = sys.modules[package] if package in sys.modules else importlib.util.find_spec(package)
        if present is None:
            raise OptionalDependencyError(STRUCTURAL_BACKEND_HINT, name=package)


def _encoder_type(path, device):
    if driver.enabled(device) and _CUDA_LIB is not None:
        from ._native_encoder import NativeEncoder, supports
        if supports(path):
            return NativeEncoder
    try:
        from .esm3di import FastESM3DiRunner
    except ImportError as exc:
        raise (missing_structural_backend(exc) or exc)
    return FastESM3DiRunner


class ParallaxModels:
    """Loaded PARALLAX encoder, RVQ codebooks, and two-distribution EVD calibrators (blastx + blastp)."""

    def __init__(self, model_dir: str | Path | None = None, device: str = "auto", quiet: bool = False, _require_scoring_version: bool = True):
        _explicit_model_dir = model_dir is not None
        _require_structural_backend(device)
        self.model_dir = resolve_model_dir(model_dir, quiet=quiet)
        self.device = _resolve_device(device)
        self._encoder_type = _encoder_type(self.model_dir, self.device)
        if getattr(self._encoder_type, 'active_encoder_path', None) == 'native_bf16':
            self.device = driver.Name(self.device)
            self.runner = self._encoder_type(self.model_dir, device=self.device)
            self._weight_source = self.runner._source
            self._first_free = self.runner._first_free
            digest = self.runner.sha256
        else:
            digest, self.runner = checked_load(
                self.model_dir / "esm3di.pt", _sha256_file,
                lambda: self._encoder_type(self.model_dir, device=self.device),
            )
        self.model_sha256 = digest[:16]
        self._checkpoint_sha256 = digest
        self.hidden_size = int(self.runner.hidden_size)
        cb = np.load(self.model_dir / "codebooks.npz")
        self.rvq_cb = np.ascontiguousarray(cb["rvq_cb"], dtype=np.float32)
        self.aa_bg = np.ascontiguousarray((cb["aa_bg"] if "aa_bg" in cb else AA_BG_PROBS).astype(np.float32))
        if "b62_probs" in cb:
            self.b62_probs = np.ascontiguousarray(cb["b62_probs"].astype(np.float32))
        else:
            logits = BLOSUM62_NATS + np.log(self.aa_bg)[None, :]
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            self.b62_probs = np.ascontiguousarray((p / p.sum(axis=1, keepdims=True)).astype(np.float32))

        alp_v = self.model_dir / VERSIONED_ALP_FILENAME
        alp_legacy = self.model_dir / "alp_dual.json"
        if alp_v.exists():
            alp_p = alp_v
        elif (not _explicit_model_dir) and _BUNDLED_ALP_PATH.is_file():
            alp_p = _BUNDLED_ALP_PATH
        elif alp_legacy.exists():
            alp_p = alp_legacy
        elif _BUNDLED_ALP_PATH.is_file():
            alp_p = _BUNDLED_ALP_PATH
        else:
            alp_p = alp_v
        if alp_p.exists():
            alp = json.loads(alp_p.read_text())
            got_sv = int(alp.get("scoring_version", 0))
            if _require_scoring_version and got_sv != SCORING_VERSION:
                raise RuntimeError(
                    f"Calibration file {alp_p} has scoring_version={got_sv}, expected {SCORING_VERSION}. "
                    f"Omit model_dir to use the bundled v0.10.2 calibration, or run `parallax.calibrate_alp(..., save_to_model_dir=True)`."
                )
            self.cal_evo = EValueCalibrator.from_dict(alp["evo"])
            self.cal_joint = EValueCalibrator.from_dict(alp["joint"])
            self.cal_evo_blastp = EValueCalibrator.from_dict(alp["evo_blastp"]) if "evo_blastp" in alp else self.cal_evo
            self.cal_joint_blastp = EValueCalibrator.from_dict(alp["joint_blastp"]) if "joint_blastp" in alp else self.cal_joint
            self.w_3di_max = float(alp.get("w_3di_max", CALIBRATED_W_3DI_MAX))
            self.c_cal = float(alp.get("c_cal", 0.6826))
            self.m_eff_blastx = float(alp.get("m_eff_blastx", 2.0))
            self.m_eff_blastp = float(alp.get("m_eff_blastp", 2.0))
        else:
            self.w_3di_max = float(CALIBRATED_W_3DI_MAX)
            self.c_cal = 0.6826
            self.m_eff_blastx = 2.0
            self.m_eff_blastp = 2.0
            self.cal_evo = EValueCalibrator(lam0=0.9009999999999998, K0=0.09688397837900652, fs_pen=CALIBRATED_FS, h_entropy=0.3862737419312173, lam_rev=0.76, K_rev=0.04515920204416465)
            self.cal_joint = EValueCalibrator(lam0=0.15, K0=3.4391174701713346e-07, fs_pen=CALIBRATED_FS_J, h_entropy=0.6560569412327446, lam_rev=0.36, K_rev=0.00014496471226033882)
            self.cal_evo_blastp = EValueCalibrator(lam0=0.8419999999999999, K0=0.025845612533191974, fs_pen=CALIBRATED_FS, h_entropy=0.3862737419312173, lam_rev=0.71, K_rev=0.015575542633879023)
            self.cal_joint_blastp = EValueCalibrator(lam0=0.155, K0=5.237766701564957e-07, fs_pen=CALIBRATED_FS_J, h_entropy=0.6560569412327446, lam_rev=0.38, K_rev=0.00021009069458451267)

        self.fold_manifold: UniversalFoldManifold | None = None
        for fm_cand in (self.model_dir / UNIV_FOLD_FILENAME, _BUNDLED_FOLD_PATH):
            if fm_cand.is_file():
                try:
                    self.fold_manifold = UniversalFoldManifold(
                        fm_cand, expected_sha256=self.model_sha256, expected_dim=self.runner.hidden_size,
                    )
                    break
                except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
                    continue
        self.fold_manifold_mid: UniversalFoldManifold | None = None
        if self.fold_manifold is not None:
            for fmm_cand in (self.model_dir / UNIV_FOLD_MID_FILENAME, _BUNDLED_FOLD_MID_PATH):
                if fmm_cand.is_file():
                    try:
                        self.fold_manifold_mid = UniversalFoldManifold(
                            fmm_cand, expected_sha256=self.model_sha256, expected_dim=self.runner.hidden_size,
                        )
                        break
                    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
                        continue
        _is_p5_1024 = (self.fold_manifold is not None and self.runner is not None and int(getattr(self.runner, "hidden_size", 0)) == 1024)
        self.tok_manifold: UniversalTokenManifold | None = load_default_token_manifold() if _is_p5_1024 else None
        if self.tok_manifold is not None:
            self.tok_manifold.bind_evo_priors(self.aa_bg, self.b62_probs)
        self.tok_manifold_legacy: UniversalTokenManifold | None = load_legacy_token_manifold() if _is_p5_1024 else None

    def tok_manifold_for_index(self, idx=None) -> UniversalTokenManifold | None:
        return tok_manifold_for_index(self, idx)

    def park_runner(self) -> bool:
        """Release resident CUDA encoder weights when target-slab VRAM is tight.

        Never drops non-reloadable custom/mock runners. Reloads transparently on
        the next `acquire_runner()` call with zero extra host RAM.
        """
        if self.runner is None or not getattr(self.runner, "_is_cuda", False):
            return False
        if not isinstance(self.runner, getattr(self, '_encoder_type', ())):
            return False
        self.runner = None
        gc.collect()
        xp = backend(self.device)
        if xp.cuda.is_available():
            xp.cuda.empty_cache()
        return True

    def acquire_runner(self):
        """Return the live encoder runner, lazily reloading it only when needed."""
        if self.runner is None:
            args = ({"_source": self._weight_source, "_first_free": self._first_free}
                    if hasattr(self, "_weight_source") else {})
            self.runner = self._encoder_type(self.model_dir, device=self.device, **args)
            self.hidden_size = int(self.runner.hidden_size)
        return self.runner



def _confidence_means(offsets, codes, lut):
    """Reproduce prefix sums with scratch bounded by positions."""
    group = 65536
    result = np.zeros(len(offsets) - 1, np.float64)
    for lo in range(0, len(result), group):
        hi = min(len(result), lo + group)
        stops = offsets[lo:hi + 1]
        ends = np.zeros(len(stops), np.float64)
        at = 0
        carry = 0.0
        for first in range(int(stops[0]), int(stops[-1]), group):
            last = min(first + group, int(stops[-1]))
            scan = np.empty(last - first + 1, np.float64)
            scan[0] = carry
            scan[1:] = lut[(codes[first:last] >> 5) & 7]
            np.cumsum(scan, out=scan)
            carry = scan[-1]
            end = stops.searchsorted(last, side='right')
            ends[at:end] = scan[stops[at:end] - first]
            at = end
        result[lo:hi] = np.diff(ends) / np.maximum(1, np.diff(stops))
    return result


class _MidFoldBlockView:
    def __init__(self, parent_blk: ParallaxBlock, pq_cb_mid: np.ndarray):
        self._parent = parent_blk
        self.n_targets = parent_blk.n_targets
        self.t_pq = parent_blk.t_pq_mid
        self.pq_centroids = pq_cb_mid
        self.has_tok_store = parent_blk.has_tok_store
        self._fm_cache = None

    def get_target_fold_gate(self, c_cal: float) -> np.ndarray:
        return self._parent.get_target_fold_gate(c_cal)

    def __getattr__(self, name: str):
        return getattr(self._parent, name)


class ParallaxBlock:
    """Memory-mapped target database block (<= ~250M AA, ~1.3 GB hot DP + PQ-60).

    Builds transient C++ seed CSR on demand (zero 36 B/res on disk!) and checks GPU VRAM
    before uploading DP store or CSR (preventing CUDA OOM on any GPU size — fixes W4 & W15!).
    """

    def __init__(
        self,
        block_dir: Path,
        block_id: int,
        global_t_offset: int,
        pq_centroids: np.ndarray | None,
        t_emb_mean: np.ndarray,
        is_legacy_v1: bool = False,
        *, partitioned: bool = False, _device=None,
    ):
        self.block_dir = block_dir
        self.block_id = block_id
        self.global_t_offset = global_t_offset
        self.pq_centroids = pq_centroids
        self.t_emb_mean = t_emb_mean
        self.is_legacy_v1 = is_legacy_v1

        self.t_offsets = np.load(block_dir / "t_offsets.npy", mmap_mode="r")
        self.t_aa = np.load(block_dir / "t_aa.npy", mmap_mode="r")
        self.t_3di = np.load(block_dir / "t_3di.npy", mmap_mode="r")
        self.t_rvq = np.load(block_dir / "t_rvq.npy", mmap_mode="r")
        meta_p = block_dir / "block_meta.json"
        bmeta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        tb_p = block_dir / "t_bias.npy"
        if len(self.t_offsets) <= 1:
            self.t_bias = np.empty(0, dtype=np.uint8)
        elif (not is_legacy_v1) and bmeta.get("t_bias_model") == T_BIAS_MODEL_ID and tb_p.exists():
            self.t_bias = np.load(tb_p, mmap_mode="r")
        else:
            self.t_bias = missing_bias(
                self.t_offsets, self.t_aa, self.t_3di,
                (lambda off, aa, s3, mat: compute_target_3di_bias_u8(off, aa, s3, mat, device=_device)) if _device is not None else compute_target_3di_bias_u8,
                MAT3DI_NATS, partitioned,
            )

        self.n_targets = len(self.t_offsets) - 1
        self.total_aa = int(self.t_offsets[-1]) if len(self.t_offsets) else 0
        self._name_data = NameColumn.read(block_dir / "names.txt")
        _titles_p = block_dir / "titles.txt"
        self._title_data = NameColumn.read(_titles_p) if _titles_p.is_file() else None

        pq_p = block_dir / "t_pq.npy"
        pq_mid_p = block_dir / "t_pq_mid.npy"
        emb_p = block_dir / "t_emb_c.npy"
        self.t_pq = np.load(pq_p, mmap_mode="r") if pq_p.exists() else None
        self.t_pq_mid = np.load(pq_mid_p, mmap_mode="r") if pq_mid_p.exists() else None
        self.t_emb_c = np.load(emb_p, mmap_mode="r") if (self.t_pq is None and emb_p.exists()) else None
        vq_p = block_dir / "t_p3_vq.npy"
        tpq_p = block_dir / "t_tok_pq4.npy"
        ttb_p = block_dir / "t_tok_bias.npy"
        ttau_p = block_dir / "t_tau.npy"
        if vq_p.exists() and tpq_p.exists() and ttb_p.exists():
            self.t_p3_vq = np.load(vq_p, mmap_mode="r")
            self.t_tok_pq4 = np.load(tpq_p, mmap_mode="r")
            self.t_tok_bias = np.load(ttb_p, mmap_mode="r")
            self.has_tok_store = (len(self.t_p3_vq) == self.total_aa and len(self.t_tok_pq4) == self.total_aa and len(self.t_tok_bias) == self.total_aa)
        else:
            self.t_p3_vq = None
            self.t_tok_pq4 = None
            self.t_tok_bias = None
            self.has_tok_store = False
        self._has_bmeta_file = meta_p.exists()
        self._raw_bmeta_tok_id = str(bmeta.get("tok_manifold") or "")
        self.tok_manifold_id = (self._raw_bmeta_tok_id or "univ_tok_p3_v2") if self.has_tok_store else ""
        self.is_dual_depth_tok = bool(self.has_tok_store and self.tok_manifold_id == "univ_tok_dual_v3")
        self._mid_view = None
        self.t_tau = np.load(ttau_p, mmap_mode="r") if ttau_p.exists() else None
        self._t_fold_gate_cache: tuple[float, np.ndarray] | None = None
        if "bg3_counts" in bmeta and len(bmeta["bg3_counts"]) == 20:
            raw_cnt3 = np.asarray(bmeta["bg3_counts"], dtype=np.int64)
        else:
            raw_cnt3 = background(self.t_3di)
        self.bg3_counts = raw_cnt3
        cnt3 = raw_cnt3.astype(np.float64) + 1.0
        self.bg3 = cnt3 / cnt3.sum()

        # Transient caches (lazily built, explicitly releasable between blocks!)
        self._csr_cpu: dict | None = None
        self._gpu_dp_dev: int | None = None
        self._gpu_dp: dict | None = None
        self._gpu_dp_tried: bool = False
        self._gpu_csr_dev: int | None = None
        self._gpu_csr: dict | None = None
        self._gpu_csr_tried: bool = False

        # Materialized contiguous host copies (lazy, for C++ ctypes calls on mmap views)
        self._host_contig: dict | None = None

    @property
    def names(self):
        # Public callers can modify this list in place. Hand out the same
        # list thereafter, including to internal users of this block.
        if isinstance(self._name_data, NameColumn):
            self._name_data = list(self._name_data)
        return self._name_data

    @names.setter
    def names(self, value):
        self._name_data = value

    def get_host_arrays(self) -> dict:
        if self._host_contig is None:
            hc = {
                "t_offsets": np.array(self.t_offsets, dtype=np.int64, copy=True),
                "t_aa": np.array(self.t_aa, dtype=np.uint8, copy=True),
                "t_3di": np.array(self.t_3di, dtype=np.uint8, copy=True),
                "t_rvq": np.array(self.t_rvq, dtype=np.uint16, copy=True),
                "t_bias": np.array(self.t_bias, dtype=np.uint8, copy=True) if len(self.t_bias) else np.empty(0, dtype=np.uint8),
            }
            if self.has_tok_store:
                hc["t_p3_vq"] = np.array(self.t_p3_vq, dtype=np.uint8, copy=True)
                hc["t_tok_pq4"] = np.array(self.t_tok_pq4, dtype=np.uint32, copy=True)
                hc["t_tok_bias"] = np.array(self.t_tok_bias, dtype=np.uint8, copy=True)
            self._host_contig = hc
        return self._host_contig

    def _target_views(self) -> dict:
        """Read-only mapped target views (zero-copy over contiguous mmap files)."""
        if self._host_contig is not None:
            return self._host_contig
        out = {
            "t_offsets": np.ascontiguousarray(self.t_offsets, dtype=np.int64),
            "t_aa": np.ascontiguousarray(self.t_aa, dtype=np.uint8),
            "t_3di": np.ascontiguousarray(self.t_3di, dtype=np.uint8),
            "t_rvq": np.ascontiguousarray(self.t_rvq, dtype=np.uint16),
            "t_bias": np.ascontiguousarray(self.t_bias, dtype=np.uint8),
        }
        if self.has_tok_store:
            out["t_p3_vq"] = np.ascontiguousarray(self.t_p3_vq, dtype=np.uint8)
            out["t_tok_pq4"] = np.ascontiguousarray(self.t_tok_pq4, dtype=np.uint32)
            out["t_tok_bias"] = np.ascontiguousarray(self.t_tok_bias, dtype=np.uint8)
        return out

    def get_target_tau(self) -> np.ndarray:
        if self.t_tau is None:
            ha = self._target_views()
            self.t_tau = compute_tau_batch_cpu(ha["t_offsets"], ha["t_aa"], True)
            _drop(self.t_aa)
        return self.t_tau

    def get_target_fold_gate(self, c_cal: float) -> np.ndarray:
        cc = round(float(c_cal), 4)
        if self._t_fold_gate_cache is not None and self._t_fold_gate_cache[0] == cc:
            return self._t_fold_gate_cache[1]
        tm = load_default_token_manifold()
        c0 = tm.mu_conf_rev if tm is not None else 0.454634
        denom = max(0.05, float(c_cal) - c0)
        toff = np.ascontiguousarray(self.t_offsets, dtype=np.int64)
        t3 = np.ascontiguousarray(self.t_3di, dtype=np.uint8)
        c_lut = (_TCONF_SQRT_LUT.astype(np.float64) ** 2).astype(np.float32)
        nt = len(toff) - 1
        gate = np.ones(nt, dtype=np.float64)
        if nt > 0 and len(t3) > 0:
            # Chunk over 65,536 targets at a time (< 10 MB scratch instead of 2.45 GB monolithic cumsum!)
            chunk_t = 65536
            from ._host_arrays import folded_prefix
            sums=folded_prefix(toff,t3,c_lut,chunk_t)
            last_res = len(t3) - 1
            for s0 in range(0, nt, chunk_t):
                s1 = min(nt, s0 + chunk_t)
                o0 = int(toff[s0])
                o1 = int(toff[s1])
                if o1 <= o0:
                    continue
                if sums is None:
                    t3_sl = t3[o0:o1]
                    c_sl = c_lut[(t3_sl >> 5) & 7]
                    csum = np.empty(len(c_sl) + 1, dtype=np.float64)
                    csum[0] = 0.0
                    np.cumsum(c_sl, dtype=np.float64, out=csum[1:])
                rel0 = toff[s0:s1] - o0
                rel1 = toff[s0 + 1:s1 + 1] - o0
                tl = np.maximum(1, rel1 - rel0).astype(np.float64)
                cmean = (csum[rel1] - csum[rel0] if sums is None else sums[s0:s1]) / tl
                first_idx = np.minimum(toff[s0:s1], last_res)
                has_pack = ((t3[first_idx] >> 5) & 7) > 0
                gate[s0:s1] = np.where(has_pack, np.clip((cmean - c0) / denom, 0.0, 1.0), 1.0)
            _drop(self.t_3di)
        self._t_fold_gate_cache = (cc, gate)
        return gate

    def get_transient_csr(self, stride: int = 1, seed_params=None, ban_masks=None) -> dict:
        if self._csr_cpu is not None:
            return self._csr_cpu
        # Legacy v1 indexes have prebuilt m6_ind.npy..d5s_p.npy on disk -> load with mmap & cast uint32 pos
        if self.is_legacy_v1 and (self.block_dir / "m6_ind.npy").exists():
            csr = {
                "w_m11": 6, "n_m11_keys": N_M11_6,
                "w_3di": 5, "n_3di_keys": N_3DI_5,
                "max_df": min(2_000_000, max(4096, self.total_aa // 40_000)),
            }
            for nm in ("m6", "m6s", "m6a", "m6b", "d5", "d5s"):
                csr[f"{nm}_ind"] = np.ascontiguousarray(np.load(self.block_dir / f"{nm}_ind.npy"), dtype=np.int64)
                csr[f"{nm}_t"] = np.ascontiguousarray(np.load(self.block_dir / f"{nm}_t.npy"), dtype=np.uint32)
                csr[f"{nm}_p"] = np.ascontiguousarray(np.load(self.block_dir / f"{nm}_p.npy"), dtype=np.uint32)
            self._csr_cpu = csr
            return csr
        ha = self._target_views()
        self._csr_cpu = build_block_seed_csr(ha["t_offsets"], ha["t_aa"], ha["t_3di"], self.total_aa, stride=stride, seed_params=seed_params, ban_masks=ban_masks)
        return self._csr_cpu

    def get_gpu_dp(self, device, *, models=None) -> dict | None:
        """VRAM-guarded GPU DP store upload."""
        xp = backend(device)
        dev = xp.device(device)
        if dev.type != "cuda" or not xp.cuda.is_available():
            return None
        dev_idx = dev.index if dev.index is not None else xp.cuda.current_device()
        owner = dev if xp.cuda is driver else dev_idx
        if self._gpu_dp is not None and self._gpu_dp_dev == owner:
            return self._gpu_dp
        if self._gpu_dp_tried and self._gpu_dp_dev == owner:
            return None
        self._gpu_dp_tried = True
        self._gpu_dp_dev = owner
        self._gpu_dp = self._upload_store(dev, self._target_views(), models=models)
        return self._gpu_dp

    @staticmethod
    def _upload_store(device, columns, *, models=None):
        from .dp import _get_cuda_l2_sm
        xp = backend(device)
        dev = xp.device(device)
        dev_idx = dev.index if dev.index is not None else xp.cuda.current_device()
        xp.cuda.set_device(dev_idx)
        need_bytes = sum(a.nbytes for a in columns.values())
        free_bytes, _ = xp.cuda.mem_get_info(dev_idx)
        if free_bytes < need_bytes + 2 * (1024 ** 3):
            xp.cuda.empty_cache()
            free_bytes, _ = xp.cuda.mem_get_info(dev_idx)
            if free_bytes < need_bytes + 2 * (1024 ** 3):
                if models is not None and hasattr(models, "park_runner") and models.park_runner():
                    free_bytes, _ = xp.cuda.mem_get_info(dev_idx)
                if free_bytes < need_bytes + 2 * (1024 ** 3):
                    return None
        budget = _get_cuda_l2_sm(dev_idx)[0]
        for attempt in range(2):
            try:
                return {
                    key: _stream.upload(a.view(np.int16) if key == "t_rvq" else (a.view(np.int32) if key == "t_tok_pq4" else a), dev, budget)
                    for key, a in columns.items()
                }
            except xp.cuda.OutOfMemoryError:
                xp.cuda.empty_cache()
                if attempt == 0 and models is not None and hasattr(models, "park_runner") and models.park_runner():
                    continue
                return None
        return None

    def _seed_store(self, device, *, count_only=False, models=None):
        xp = backend(device)
        dev = xp.device(device)
        if not _HAS_CUDA_PREF or dev.type != "cuda" or not xp.cuda.is_available():
            return None
        keys = ("t_offsets", "t_aa", "t_3di")
        if not count_only:
            keys += ("t_bias",)
        return self._upload_store(device, {key: getattr(self, key) for key in keys}, models=models)

    def get_gpu_csr(self, device, seed_params=None, ban_masks=None, *, store=None, models=None, retain=True) -> dict | None:
        """VRAM-guarded GPU CSR upload (exact same algorithm as CPU; falls back cleanly if VRAM tight)."""
        xp = backend(device)
        dev = xp.device(device)
        if not _HAS_CUDA_PREF or dev.type != "cuda" or not xp.cuda.is_available():
            return None
        dev_idx = dev.index if dev.index is not None else xp.cuda.current_device()
        owner = dev if xp.cuda is driver else dev_idx
        reserve = 3 * (1024 ** 3)
        if self._gpu_csr is not None and self._gpu_csr_dev == owner:
            pending = self._gpu_csr.get('shard_bytes', 0)
            if pending and xp.cuda.mem_get_info(dev_idx)[0] < reserve + pending:
                xp.cuda.empty_cache()
                if xp.cuda.mem_get_info(dev_idx)[0] < reserve + pending:
                    if models is not None and hasattr(models, 'park_runner'):
                        models.park_runner()
                    if xp.cuda.mem_get_info(dev_idx)[0] < reserve + pending:
                        self._gpu_csr.clear()
                        self._gpu_csr = None
            return self._gpu_csr
        if self._gpu_csr_tried and self._gpu_csr_dev == owner:
            return None
        self._gpu_csr_tried = True
        self._gpu_csr_dev = owner
        xp.cuda.set_device(dev_idx)
        if self._csr_cpu is None and not self.is_legacy_v1:
            t_gpu = store if store is not None else self.get_gpu_dp(dev, models=models)
            if t_gpu is not None:
                sp_use = seed_params if seed_params is not None else choose_block_seed_params(self.total_aa)
                for attempt in range(2):
                    xp.cuda.empty_cache()
                    free_bytes, _ = xp.cuda.mem_get_info(dev_idx)
                    try:
                        budget = free_bytes - reserve
                        self._gpu_csr = build_block_seed_csr_cuda(
                            t_gpu, budget, seed_params=sp_use, ban_masks=ban_masks,
                            slab_bytes=(_WINDOW if xp.cuda is driver else budget if retain else 5 * DEFAULT_BLOCK_AA_LIMIT),
                        )
                    except xp.cuda.OutOfMemoryError:
                        self._gpu_csr = None
                        xp.cuda.empty_cache()
                    if self._gpu_csr is not None:
                        return self._gpu_csr
                    if attempt == 0 and models is not None and hasattr(models, "park_runner") and models.park_runner():
                        continue
                    break
        csr = self.get_transient_csr(seed_params=seed_params, ban_masks=ban_masks)
        need_bytes = sum(
            csr[f"{nm}_{s}"].nbytes
            for nm in ("m6", "m6s", "m6a", "m6b", "d5", "d5s")
            for s in ("ind", "t", "p")
        )
        need_bytes += self.total_aa * 4
        free_bytes, _ = xp.cuda.mem_get_info(dev_idx)
        if free_bytes < need_bytes + reserve:
            return None
        g = {key: csr[key] for key in ("w_m11", "n_m11_keys", "w_3di", "n_3di_keys", "max_df")}
        g["aa2m11"] = to_device(np.ascontiguousarray(AA_TO_M11, dtype=np.uint8), dev)
        for nm in ("m6", "m6s", "m6a", "m6b", "d5", "d5s"):
            g[f"{nm}_ind"] = to_device(csr[f"{nm}_ind"], dev)
            g[f"{nm}_t"] = to_device(csr[f"{nm}_t"].view(np.int32), dev)
            g[f"{nm}_p"] = to_device(csr[f"{nm}_p"].view(np.int32), dev)
        self._gpu_csr = g
        return self._gpu_csr

    def dense_topk(self, q_emb_c: np.ndarray, top_k: int, device: str = "cuda", return_scores: bool = False):
        """Memory-bounded dense top-K retrieval over this block (PQ-60 for v2, chunked fp16 for legacy v1)."""
        K = min(int(top_k), self.n_targets)
        if len(q_emb_c) == 0 or K <= 0:
            e_i = np.empty((len(q_emb_c), 0), dtype=np.int32)
            return (e_i, np.empty((len(q_emb_c), 0), dtype=np.float32)) if return_scores else e_i
        if self.t_pq is not None and self.pq_centroids is not None:
            idx, sc = pq60_topk_cosine(q_emb_c, self.t_pq, self.pq_centroids, K, device=device)
            return (idx, sc) if return_scores else idx
        # Legacy v1 float16 chunked GEMM (bounded chunk memory)
        import torch
        use_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
        dev = torch.device(str(device) if use_gpu else "cpu")
        Q = q_emb_c.shape[0]; N = self.n_targets
        t_chunk = min(N, 131_072 if use_gpu else 32_768)
        q_chunk = max(1, min(Q, (16_000_000 if use_gpu else 8_000_000) // max(1, t_chunk)))
        out = np.empty((Q, K), dtype=np.int32)
        out_s = np.empty((Q, K), dtype=np.float32) if return_scores else None
        with torch.no_grad():
            for qs in range(0, Q, q_chunk):
                qe = min(Q, qs + q_chunk)
                qb = torch.from_numpy(np.ascontiguousarray(q_emb_c[qs:qe], dtype=np.float32)).to(dev)
                if use_gpu:
                    qb = qb.half()
                bv = None; bi = None
                for ts in range(0, N, t_chunk):
                    te = min(N, ts + t_chunk)
                    tb = torch.from_numpy(np.ascontiguousarray(self.t_emb_c[ts:te], dtype=np.float16)).to(dev)
                    if not use_gpu:
                        tb = tb.float()
                    sim = qb @ tb.T
                    kl = min(K, te - ts)
                    lv, li = torch.topk(sim.float(), k=kl, dim=1)
                    li = li + ts
                    if bv is None:
                        bv, bi = lv, li
                    else:
                        mv = torch.cat([bv, lv], dim=1); mi = torch.cat([bi, li], dim=1)
                        bv, sel = torch.topk(mv, k=K, dim=1)
                        bi = torch.gather(mi, 1, sel)
                out[qs:qe] = bi.cpu().numpy().astype(np.int32)
                if out_s is not None: out_s[qs:qe] = bv.cpu().numpy().astype(np.float32)
        return (out, out_s) if return_scores else out


    def dense_topk_windows(self, win_pooled: np.ndarray, top_k: int, device: str = "cuda", return_scores: bool = False, fold_manifold=None):
        """Per-window dense top-K (max across 3 reading frames before top-K -> exact <=128 pairs/window!)."""
        W, _, D = win_pooled.shape
        K = min(int(top_k), self.n_targets)
        if W == 0 or K <= 0:
            e_i = np.empty((W, 0), dtype=np.int32)
            return (e_i, np.empty((W, 0), dtype=np.float32)) if return_scores else e_i
        if self.has_tok_store and fold_manifold is not None and fold_manifold.supports_block(self):
            return fold_manifold.dense_topk_windows_whitened(win_pooled, self, K, device=device, return_scores=return_scores)
        wn = np.linalg.norm(win_pooled, axis=2)  # (W, 3)
        w_valid = wn > 1e-6
        q_c = win_pooled - self.t_emb_mean[None, None, :]
        q_c /= np.maximum(1e-8, np.linalg.norm(q_c, axis=2, keepdims=True))
        if self.t_pq is not None and self.pq_centroids is not None:
            return pq60_topk_windows_cosine(q_c, w_valid, self.t_pq, self.pq_centroids, K, device=device, return_scores=return_scores)
        # Legacy v1 float16 chunked GEMM with 3-frame max pooling
        import torch
        use_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
        dev = torch.device(str(device) if use_gpu else "cpu")
        N = self.n_targets
        t_chunk = min(N, 131_072 if use_gpu else 32_768)
        w_chunk = max(1, min(W, (5_000_000 if use_gpu else 2_000_000) // max(1, t_chunk)))
        out = np.empty((W, K), dtype=np.int32)
        out_s = np.empty((W, K), dtype=np.float32) if return_scores else None
        with torch.no_grad():
            for ws in range(0, W, w_chunk):
                we = min(W, ws + w_chunk); cw = we - ws
                qb = torch.from_numpy(np.ascontiguousarray(q_c[ws:we].reshape(cw * 3, D), dtype=np.float32)).to(dev)
                if use_gpu: qb = qb.half()
                vm = torch.from_numpy(np.ascontiguousarray(w_valid[ws:we], dtype=bool)).to(dev).unsqueeze(-1)
                bv = None; bi = None
                for ts in range(0, N, t_chunk):
                    te = min(N, ts + t_chunk)
                    tb = torch.from_numpy(np.array(self.t_emb_c[ts:te], dtype=np.float16, copy=True)).to(dev)
                    if not use_gpu: tb = tb.float()
                    sim = (qb @ tb.T).float().view(cw, 3, te - ts).masked_fill(~vm, -1e4).max(dim=1).values
                    kl = min(K, te - ts)
                    lv, li = torch.topk(sim, k=kl, dim=1)
                    li = li + ts
                    if bv is None: bv, bi = lv, li
                    else:
                        mv = torch.cat([bv, lv], dim=1); mi = torch.cat([bi, li], dim=1)
                        bv, sel = torch.topk(mv, k=K, dim=1); bi = torch.gather(mi, 1, sel)
                out[ws:we] = bi.cpu().numpy().astype(np.int32)
                if out_s is not None: out_s[ws:we] = bv.cpu().numpy().astype(np.float32)
        return (out, out_s) if return_scores else out

    def dense_topk_windows_per_target(
        self,
        win_pooled_3f: np.ndarray,
        top_k_wins: int,
        device="cuda",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact query-independent transpose of `dense_topk_windows` for swapped tblastn / tblastx D2."""
        W = int(win_pooled_3f.shape[0])
        N = int(self.n_targets)
        if W == 0 or N == 0 or top_k_wins <= 0 or self.t_pq is None or self.pq_centroids is None:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        k_eff = min(W, int(top_k_wins))

        mu_raw = self.t_emb_mean.astype(np.float32) if getattr(self, 't_emb_mean', None) is not None else None
        wp = np.asarray(win_pooled_3f, dtype=np.float32)
        if mu_raw is not None and mu_raw.shape[0] == wp.shape[2]:
            wp = wp - mu_raw[None, None, :]
        wn = np.linalg.norm(wp, axis=2, keepdims=True)
        valid_f = (wn[:, :, 0] > 1e-6)
        wp = np.where(valid_f[:, :, None], wp / np.maximum(wn, 1e-8), 0.0).astype(np.float32)

        if driver.owns(device) or not str(device).startswith("cuda"):
            cb = np.asarray(self.pq_centroids, dtype=np.float32)
            M, _, ds = cb.shape
            D = M * ds
            tpq_all = self.t_pq
            t_chunk = min(N, 2048)
            w_chunk = min(W, 2048)
            out_w = np.empty((N, k_eff), dtype=np.int32)
            ar_m = np.arange(M)[None, :]
            for ts in range(0, N, t_chunk):
                te = min(N, ts + t_chunk)
                bt = te - ts
                codes = np.asarray(tpq_all[ts:te], dtype=np.int64)
                t_vec = cb[ar_m, codes].reshape(bt, D)
                tn = np.linalg.norm(t_vec, axis=1, keepdims=True)
                t_vec = (t_vec / np.maximum(tn, np.float32(1e-8))).astype(np.float32, copy=False)
                best_k = np.full((bt, k_eff), -(1 << 62), dtype=np.int64)
                best_s = np.full((bt, k_eff), -1e9, dtype=np.float32)
                best_i = np.full((bt, k_eff), -1, dtype=np.int64)
                for ws in range(0, W, w_chunk):
                    we = min(W, ws + w_chunk)
                    bw = we - ws
                    sc3 = (t_vec @ wp[ws:we].reshape(bw * 3, D).T).reshape(bt, bw, 3)
                    sc3 = np.where(valid_f[ws:we][None, :, :], sc3, np.float32(-1e9))
                    sc_w = sc3.max(axis=2)
                    idx_w = np.broadcast_to(np.arange(ws, we, dtype=np.int64)[None, :], (bt, bw))
                    sc_q = np.rint(sc_w.astype(np.float64) * 1e6).astype(np.int64)
                    key_w = (sc_q << 31) + (W - 1 - idx_w)
                    if ws == 0 and bw <= k_eff:
                        best_k[:, :bw] = key_w
                        best_s[:, :bw] = sc_w
                        best_i[:, :bw] = idx_w
                    else:
                        if ws == 0:
                            ck, cs, ci = key_w, sc_w, idx_w
                        else:
                            ck = np.concatenate((best_k, key_w), axis=1)
                            cs = np.concatenate((best_s, sc_w), axis=1)
                            ci = np.concatenate((best_i, idx_w), axis=1)
                        if ck.shape[1] > k_eff:
                            part = np.argpartition(-ck, k_eff - 1, axis=1)[:, :k_eff]
                            pk = np.take_along_axis(ck, part, axis=1)
                            ps = np.take_along_axis(cs, part, axis=1)
                            pi = np.take_along_axis(ci, part, axis=1)
                            ord_p = np.argsort(-pk, axis=1)
                            best_k = np.take_along_axis(pk, ord_p, axis=1)
                            best_s = np.take_along_axis(ps, ord_p, axis=1)
                            best_i = np.take_along_axis(pi, ord_p, axis=1)
                        else:
                            ord_p = np.argsort(-ck, axis=1)
                            best_k = np.take_along_axis(ck, ord_p, axis=1)
                            best_s = np.take_along_axis(cs, ord_p, axis=1)
                            best_i = np.take_along_axis(ci, ord_p, axis=1)
                valid_sel = (best_s > -1e8) & (best_i >= 0)
                out_w[ts:te] = np.where(valid_sel, best_i, -1).astype(np.int32)
            t_idx, _ = np.nonzero(out_w >= 0)
            w_idx = out_w[out_w >= 0]
            return w_idx.astype(np.int32), t_idx.astype(np.int32)

        import torch
        use_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
        dev = torch.device(str(device) if use_gpu else "cpu")
        with torch.no_grad():
            wp_t = torch.from_numpy(wp).to(dev)
            vf_t = torch.from_numpy(valid_f).to(dev)
            cb = torch.from_numpy(self.pq_centroids.astype(np.float32)).to(dev)
            M, K_pq, ds = cb.shape
            tpq_all = self.t_pq
            t_chunk = min(N, 2048 if use_gpu else 512)
            w_chunk = min(W, 2048 if use_gpu else 512)
            out_w = np.empty((N, k_eff), dtype=np.int32)
            ar_m = torch.arange(M, device=dev).unsqueeze(0)
            for ts in range(0, N, t_chunk):
                te = min(N, ts + t_chunk)
                bt = te - ts
                codes = torch.from_numpy(np.array(tpq_all[ts:te], dtype=np.uint8, copy=True)).to(dev, dtype=torch.long)
                t_vec = cb[ar_m, codes].reshape(bt, M * ds)
                tn = torch.linalg.norm(t_vec, dim=1, keepdim=True)
                t_vec = t_vec / torch.clamp(tn, min=1e-8)
                best_s = torch.full((bt, k_eff), -1e9, dtype=torch.float32, device=dev)
                best_i = torch.full((bt, k_eff), -1, dtype=torch.int64, device=dev)
                for ws in range(0, W, w_chunk):
                    we = min(W, ws + w_chunk)
                    bw = we - ws
                    sc3 = torch.matmul(t_vec, wp_t[ws:we].reshape(bw * 3, M * ds).T).reshape(bt, bw, 3)
                    sc3 = sc3.masked_fill(~vf_t[ws:we].unsqueeze(0), -1e9)
                    sc_w = sc3.max(dim=2).values
                    idx_w = torch.arange(ws, we, dtype=torch.int64, device=dev).unsqueeze(0).expand(bt, bw)
                    sc_q = torch.round(sc_w.to(torch.float64) * 1e6).to(torch.int64)
                    key_w = (sc_q << 31) + (W - 1 - idx_w)
                    if ws == 0 and bw <= k_eff:
                        best_k = torch.full((bt, k_eff), -(1 << 62), dtype=torch.int64, device=dev)
                        best_k[:, :bw] = key_w
                        best_s[:, :bw] = sc_w
                        best_i[:, :bw] = idx_w
                    elif ws == 0:
                        top_k_v, top_pos = torch.topk(key_w, k_eff, dim=1, largest=True, sorted=True)
                        best_k = top_k_v
                        best_s = torch.gather(sc_w, 1, top_pos)
                        best_i = torch.gather(idx_w, 1, top_pos)
                    else:
                        comb_k = torch.cat([best_k, key_w], dim=1)
                        comb_s = torch.cat([best_s, sc_w], dim=1)
                        comb_i = torch.cat([best_i, idx_w], dim=1)
                        best_k, top_pos = torch.topk(comb_k, k_eff, dim=1, largest=True, sorted=True)
                        best_s = torch.gather(comb_s, 1, top_pos)
                        best_i = torch.gather(comb_i, 1, top_pos)
                valid_sel = (best_s > -1e8) & (best_i >= 0)
                out_w[ts:te] = torch.where(valid_sel, best_i, torch.full_like(best_i, -1)).cpu().numpy().astype(np.int32)
        t_idx, _ = np.nonzero(out_w >= 0)
        w_idx = out_w[out_w >= 0]
        return w_idx.astype(np.int32), t_idx.astype(np.int32)

    def _release_dp(self):
        # The encoder and DP use disjoint phases. Keep expensive posting
        # tables and fold codes warm, not a second copy of every residue.
        self._gpu_dp = None
        self._gpu_dp_tried = False

    def get_mid_view(self, fm_mid: UniversalFoldManifold | None):
        if not self.has_tok_store or fm_mid is None or self.t_pq_mid is None or len(self.t_pq_mid) != self.n_targets or fm_mid.pq_centroids_univ is None:
            return None
        mv = getattr(self, '_mid_view', None)
        if mv is None or mv.t_pq is not self.t_pq_mid:
            mv = _MidFoldBlockView(self, fm_mid.pq_centroids_univ)
            self._mid_view = mv
        return mv

    def _clear_buffers(self):
        self._csr_cpu = None
        self._release_dp()
        self._gpu_csr = None
        self._gpu_csr_tried = False
        self._host_contig = None
        self._fm_cache = None
        mv = getattr(self, '_mid_view', None)
        if mv is not None:
            mv._fm_cache = None
        self._mid_view = None

    def release_transient(self):
        """Free transient CSR and GPU tensors (called between blocks on multi-block databases)."""
        self._clear_buffers()
        if getattr(self, "_execution", None):
            self._execution.clear()
        for key in ("t_aa", "t_3di", "t_rvq", "t_bias", "t_pq", "t_pq_mid", "t_p3_vq", "t_tok_pq4", "t_tok_bias", "t_tau"):
            field = getattr(self, key, None)
            if field is not None:
                _drop(field)
        driver.trim_if_active()
        if "torch" in sys.modules:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _get_ban_masks(idx, device, models=None):
    try:
        return idx.get_global_seed_ban_masks(device, models=models)
    except TypeError:
        return idx.get_global_seed_ban_masks(device)


class ParallaxIndex:
    """Block-sharded mmap PARALLAX target index (v2 native, v1 backward-compatible)."""

    def __init__(self, index_dir: str | Path, *, _device=None):
        self.index_dir = Path(index_dir)
        man_p = self.index_dir / "manifest.json"
        if man_p.exists():
            man = json.loads(man_p.read_text())
            if man.get("mode") == "aa_only":
                raise ValueError(
                    f"Index {self.index_dir} is a sequence-only fast CPU index (mode='aa_only'). "
                    "Pass --fast to search it on CPU, or rebuild with `parallax makedb` (without --fast) for full ProstT5 structural search."
                )
            idx_sv = man.get("scoring_version")
            self._manifest_tok_id = str(man.get("tok_manifold") or "")
            self.tok_manifold_id = self._manifest_tok_id
            if idx_sv is not None and int(idx_sv) != SCORING_VERSION:
                raise ValueError(
                    f"Index {self.index_dir} has scoring_version={idx_sv}, expected {SCORING_VERSION}. "
                    "Rebuild the index with `parallax makedb`."
                )
            self.format_version = int(man.get("format_version", 2))
            self.t_conf_packed = bool(man.get("t_conf_packed", False))
            self.model_sha256 = man.get("model_sha256", "")
            self.t_emb_mean = np.load(self.index_dir / "t_emb_mean.npy")
            pq_cb_p = self.index_dir / "pq_centroids.npy"
            self.pq_centroids = np.load(pq_cb_p) if pq_cb_p.exists() else None
            self.blocks: list[ParallaxBlock] = []
            g_off = 0
            for bi in range(int(man["n_blocks"])):
                bdir = self.index_dir / "blocks" / f"b{bi:04d}"
                blk = ParallaxBlock(bdir, bi, g_off, self.pq_centroids, self.t_emb_mean,
                                    partitioned=int(man["n_blocks"]) > 1)
                self.blocks.append(blk)
                g_off += blk.n_targets
            self.n_targets = sum(b.n_targets for b in self.blocks)
            self.total_aa = sum(b.total_aa for b in self.blocks)
            self._sync_uniform_tok_manifold()
        else:
            # Backward-compatible v1 single-directory index
            self.format_version = 1
            self.t_conf_packed = False
            self._manifest_tok_id = ""
            self.tok_manifold_id = ""
            self.model_sha256 = ""
            self.t_emb_mean = np.load(self.index_dir / "t_emb_mean.npy")
            self.pq_centroids = None
            blk = ParallaxBlock(self.index_dir, 0, 0, None, self.t_emb_mean, is_legacy_v1=True, _device=_device)
            self.blocks = [blk]
            self.n_targets = blk.n_targets
            self.total_aa = blk.total_aa

        # Global empirical 3Di background weighted across blocks
        if self.blocks:
            cnt_tot = np.zeros(20, dtype=np.int64)
            for b in self.blocks:
                cnt_tot += b.bg3_counts
            bg = cnt_tot.astype(np.float64) + 1.0
            self.bg3 = bg / bg.sum()
        else:
            self.bg3 = np.full(20, 0.05, dtype=np.float64)
        self._global_ban_masks = None

    def get_global_seed_ban_masks(self, device: str | torch.device | None = None, *, models=None):
        """Compute exact global per-key max_df ban masks across all blocks (cached once -> 100% 1b==Nb parity!)."""
        if len(self.blocks) <= 1:
            return None
        if self._global_ban_masks is not None:
            return self._global_ban_masks
        sp = choose_block_seed_params(self.total_aa)
        max_df = int(sp[4])
        tot_df = None
        for blk in self.blocks:
            tg = blk._seed_store(device, count_only=True, models=models) if (device is not None and str(device).startswith("cuda")) else None
            c_b = count_block_seed_df(blk.t_offsets, blk.t_aa, blk.t_3di, sp, t_gpu=tg)
            if tot_df is None:
                tot_df = [c.copy() for c in c_b]
            else:
                for ti in range(6):
                    tot_df[ti] += c_b[ti]
            blk.release_transient()
            del tg, c_b
        if tot_df is None:
            self._global_ban_masks = None
            return None
        if max_df <= 0:
            self._global_ban_masks = tuple(np.ascontiguousarray(c, dtype=np.int64) for c in tot_df)
            return self._global_ban_masks
        empty_i32 = np.empty(0, dtype=np.int32)
        l1_maps = [_make_ext_id_map(tot_df[ti], max_df) for ti in range(6)]
        if not any(m1 > 0 for _, m1 in l1_maps):
            self._global_ban_masks = tuple(np.ascontiguousarray(c, dtype=np.int64) for c in tot_df)
            return self._global_ban_masks
        tot_l1 = [np.zeros(m1 * (12 if ti < 4 else 21), dtype=np.int64) if m1 > 0 else None for ti, (_, m1) in enumerate(l1_maps)]
        for blk in self.blocks:
            tg = blk._seed_store(device, count_only=True, models=models) if (device is not None and str(device).startswith("cuda")) else None
            for ti, (l1_id, m1) in enumerate(l1_maps):
                if m1 > 0:
                    tot_l1[ti] += count_ext_block_seed_level(blk.t_offsets, blk.t_aa, blk.t_3di, sp, ti, l1_id, m1, empty_i32, 0, 1, t_gpu=tg)
            blk.release_transient()
            del tg
        l2_maps = [(_make_ext_id_map(tot_l1[ti], max_df) if tot_l1[ti] is not None else (empty_i32, 0)) for ti in range(6)]
        tot_l2 = [np.zeros(m2 * (12 if ti < 4 else 21), dtype=np.int64) if m2 > 0 else None for ti, (_, m2) in enumerate(l2_maps)]
        if any(m2 > 0 for _, m2 in l2_maps):
            for blk in self.blocks:
                tg = blk._seed_store(device, count_only=True, models=models) if (device is not None and str(device).startswith("cuda")) else None
                for ti in range(6):
                    l1_id, m1 = l1_maps[ti]
                    l2_id, m2 = l2_maps[ti]
                    if m2 > 0:
                        tot_l2[ti] += count_ext_block_seed_level(blk.t_offsets, blk.t_aa, blk.t_3di, sp, ti, l1_id, m1, l2_id, m2, 2, t_gpu=tg)
                blk.release_transient()
                del tg
        out_bm = []
        for ti in range(6):
            c0 = np.ascontiguousarray(tot_df[ti], dtype=np.int64)
            l1_id, m1 = l1_maps[ti]
            if m1 == 0:
                out_bm.append(c0)
            else:
                l2_id, m2 = l2_maps[ti]
                c0_eff = c0.copy()
                c0_eff[l1_id >= 0] = 0
                c1_eff = tot_l1[ti].copy()
                if m2 > 0:
                    c1_eff[l2_id >= 0] = 0
                parts = [c0_eff, c1_eff] + ([tot_l2[ti]] if m2 > 0 else [])
                gdf_all = np.ascontiguousarray(np.concatenate(parts), dtype=np.int64)
                out_bm.append(wrap_ext_seed_df(c0, (gdf_all, l1_id, m1, l2_id, m2)))
        self._global_ban_masks = tuple(out_bm)
        return self._global_ban_masks

    # Backward-compatible convenience properties for single-block indexes & tests
    @property
    def t_offsets(self): return self.blocks[0].t_offsets
    @property
    def t_aa(self): return self.blocks[0].t_aa
    @property
    def t_3di(self): return self.blocks[0].t_3di
    @property
    def t_rvq(self): return self.blocks[0].t_rvq
    @property
    def t_bias(self): return self.blocks[0].t_bias
    def _sync_uniform_tok_manifold(self) -> str:
        uid = resolve_uniform_tok_manifold_id(self.blocks, getattr(self, "_manifest_tok_id", ""))
        self.tok_manifold_id = uid
        if uid:
            is_dual = (uid == "univ_tok_dual_v3")
            for b in self.blocks:
                b.tok_manifold_id = uid
                b.is_dual_depth_tok = is_dual
        else:
            for b in self.blocks:
                b.has_tok_store = False
                b.tok_manifold_id = ""
                b.is_dual_depth_tok = False
                b.t_pq_mid = None
        return uid

    @property
    def has_tok_store(self) -> bool:
        return bool(resolve_uniform_tok_manifold_id(self.blocks, getattr(self, "_manifest_tok_id", "")))
    @property
    def has_dual_depth_tok(self) -> bool:
        return resolve_uniform_tok_manifold_id(self.blocks, getattr(self, "_manifest_tok_id", "")) == "univ_tok_dual_v3"
    @property
    def names(self):
        if len(self.blocks) == 1:
            return self.blocks[0].names
        out = []
        for b in self.blocks:
            out.extend(b.names)
        return out

    def check_model_compatibility(self, models: ParallaxModels):
        if self.model_sha256 and models.model_sha256 and self.model_sha256 != models.model_sha256:
            raise RuntimeError(
                f"Index at {self.index_dir} was built with model {self.model_sha256}, "
                f"but loaded model is {models.model_sha256}. Rebuild index or pass matching --model-dir."
            )


def _center_rows(x, mean):
    for i in range(0, len(x), PQ_TILE):
        tile = x[i:i + PQ_TILE]
        tile -= mean[None, :]
        tile /= np.maximum(1e-8, np.linalg.norm(tile, axis=1, keepdims=True))


def _residue_columns(directory, size, first, values, names=("t_aa", "t_3di", "t_rvq", "t_bias")):
    """Append contiguous output ranges to their final files, not to scratch."""
    for name, data in zip(names, values):
        with (directory / (name + ".npy")).open("wb" if first else "ab") as file:
            if first:
                header = np.lib.format.header_data_from_array_1_0(data)
                header["shape"] = (size,)
                np.lib.format.write_array_header_1_0(file, header)
            data.tofile(file)


def _encode_target_block(
    recs: list[tuple[str, str]], models: ParallaxModels, encode_chunk: int = 8192, _already_sorted: bool = False,
    _reuse=None, _consume=None, _tok_out: dict | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Encode a block of protein records into compact hot DP store + optional token columns & embeddings."""
    names = [nm for nm, _ in recs]
    n_t = len(recs)
    t_offsets = np.zeros(n_t + 1, dtype=np.int64)
    lens = np.fromiter((len(s) for _, s in recs), count=n_t, dtype=np.int64)
    if n_t > 0:
        np.cumsum(lens, out=t_offsets[1:])
    tot = int(t_offsets[-1])

    t_aa = np.empty(tot, dtype=np.uint8)
    for (name, seq), a, b in zip(recs, t_offsets, t_offsets[1:]):
        t_aa[a:b] = np.frombuffer(_canonical_index._aa_bytes_from_str(seq), dtype=np.uint8)
    aa_list = [t_aa[a:b] for a, b in zip(t_offsets, t_offsets[1:])]
    t_3di = np.empty(tot, dtype=np.uint8)
    t_rvq = np.empty(tot, dtype=np.uint16)
    acquire = getattr(models, 'acquire_runner', lambda: models.runner)
    _runner_init = acquire()
    t_emb_raw = (np.zeros((n_t, _runner_init.hidden_size), dtype=np.float32)
                 if _consume is None else None)
    _tm_raw = getattr(models, 'tok_manifold', None)
    _tm_enc = _tm_raw if (_tok_out is not None and _tm_raw is not None and _tm_raw.supports_runner(_runner_init)) else None
    _fmm_enc = getattr(models, 'fold_manifold_mid', None) if (_tm_enc is not None and getattr(_tm_enc, 'is_dual_depth', False)) else None
    _cb_mid_enc = getattr(_fmm_enc, 'pq_centroids_univ', None) if _fmm_enc is not None else None
    t_p3_vq = np.zeros(tot, dtype=np.uint8) if _tm_enc is not None else None
    t_tok_pq4 = np.zeros(tot, dtype=np.uint32) if _tm_enc is not None else None
    t_tok_bias = np.zeros(tot, dtype=np.uint8) if _tm_enc is not None else None
    t_tau_reuse = np.zeros(n_t, dtype=np.float32) if _tm_enc is not None else None
    t_pq_mid = np.zeros((n_t, _cb_mid_enc.shape[0]), dtype=np.uint8) if _cb_mid_enc is not None else None

    native_enc = hasattr(_runner_init, "encode_targets")
    if not native_enc:
        import torch
        dev = torch.device(str(models.device) if (str(models.device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
        aa_bg_log_t = torch.from_numpy(np.log(models.aa_bg)).to(dev)
        b62_probs_t = torch.from_numpy(models.b62_probs).to(dev)
        b62_nats_t = torch.from_numpy(BLOSUM62_NATS).to(dev)
        rvq_cb_t = torch.from_numpy(np.ascontiguousarray(models.rvq_cb, dtype=np.float32)).to(dev)
    else:
        dev = models.device

    if _reuse is not None:
        if not _already_sorted:
            raise ValueError("Partial transfer requires canonical record order")
        _reuse.transfer(aa_list, t_offsets, t_3di, t_rvq, tok_arrays=(t_p3_vq, t_tok_pq4, t_tok_bias, t_tau_reuse, t_pq_mid) if _tm_enc is not None else None)
    if _already_sorted:
        canon_ord = np.arange(n_t, dtype=np.int64)
    else:
        canon_ord = np.array(
            sorted(range(n_t), key=lambda i: (len(aa_list[i]), hashlib.blake2b(aa_list[i].tobytes(), digest_size=8).digest())),
            dtype=np.int64,
        )
    ctx_mgr = nullcontext() if native_enc else torch.no_grad()
    with ctx_mgr:
        for s in range(0, n_t, encode_chunk):
            e = min(n_t, s + encode_chunk)
            idxs = canon_ord[s:e]
            if _reuse is not None:
                idxs = idxs[~_reuse.hit[s:e]]
                if not len(idxs):
                    continue
            sub_aa = [aa_list[int(i)] for i in idxs]
            _tb_tok: dict = {}
            _tb_kw = (
                {'tok_manifold': _tm_enc, 'tok_out': _tb_tok, 'need_tok_query_z': False, 'tok_c_cal': float(getattr(models, 'c_cal', 0.6901))}
                if _tm_enc is not None else {}
            )
            runner_cur = acquire()
            if hasattr(runner_cur, "encode_targets"):
                values, residuals = runner_cur.encode_targets(
                    sub_aa, models.aa_bg, models.b62_probs, BLOSUM62_NATS, models.rvq_cb, **_tb_kw,
                )
                s3_t1, _, conf_l, pssm_l, pooled = values
            else:
                residuals = None
                s3_t1, _, conf_l, pssm_l, pooled = runner_cur.encode_aa_list(sub_aa, need_pssm=True, need_pooled=True, **_tb_kw)
            c_aa = []; c_ps = []; spans = []
            for ii, orig_i in enumerate(idxs):
                oi = int(orig_i)
                aa_arr = sub_aa[ii]; L = len(aa_arr)
                if L == 0:
                    continue
                ps_i = int(t_offsets[oi]); pe_i = int(t_offsets[oi + 1])
                t3_code = (1 + np.clip(np.rint(conf_l[ii] * 6.0).astype(np.int32), 0, 6)).astype(np.uint8)
                t_3di[ps_i:pe_i] = (s3_t1[ii] & np.uint8(0x1F)) | (t3_code << np.uint8(5))
                if _tm_enc is not None and 'p3_vq' in _tb_tok:
                    t_p3_vq[ps_i:pe_i] = _tb_tok['p3_vq'][ii]
                    t_tok_pq4[ps_i:pe_i] = _tb_tok['tok_pq4'][ii]
                if residuals is not None:
                    t_rvq[ps_i:pe_i] = residuals[ii]
                else:
                    c_aa.append(aa_arr); c_ps.append(pssm_l[ii]); spans.append((ps_i, pe_i))
            if c_aa:
                aa_host = np.concatenate(c_aa)
                ps_host = np.concatenate(c_ps, axis=0)
                rvq_sub = np.empty(len(aa_host), np.uint16)
                for start in range(0, len(aa_host), RVQ_TILE):
                    region = slice(start, start + RVQ_TILE)
                    aa_c = torch.from_numpy(aa_host[region].astype(np.int64)).to(dev).clamp(max=19)
                    ps_c = torch.from_numpy(ps_host[region]).to(dev)
                    p_evo = torch.softmax(ps_c + aa_bg_log_t, dim=-1)
                    p_post = 0.5 * b62_probs_t[aa_c] + 0.5 * p_evo
                    delta_m_g = (torch.log(p_post.clamp_min(1e-5)) - aa_bg_log_t) - b62_nats_t[aa_c]
                    del aa_c, ps_c, p_evo, p_post
                    packed = encode_rvq_4x16_tensor(delta_m_g, rvq_cb_t)
                    rvq_sub[region] = packed.cpu().numpy()
                    del delta_m_g, packed
                del aa_host, ps_host

                cur = 0
                for ps_i, pe_i in spans:
                    L = pe_i - ps_i
                    t_rvq[ps_i:pe_i] = rvq_sub[cur : cur + L]
                    cur += L
                del rvq_sub
            del pssm_l, s3_t1, conf_l, c_ps, c_aa, residuals
            if t_pq_mid is not None and 'mid_pooled' in _tb_tok:
                _mp_tile = np.array(_tb_tok['mid_pooled'], dtype=np.float32, order='C', copy=True)
                _center_rows(_mp_tile, _fmm_enc.mu_raw_np)
                if hasattr(runner_cur, "product_codes"):
                    t_pq_mid[idxs] = runner_cur.product_codes(_mp_tile, _cb_mid_enc)
                else:
                    t_pq_mid[idxs] = encode_pq60(_mp_tile, _cb_mid_enc, device=str(dev))
                del _mp_tile
            if _consume is None:
                t_emb_raw[idxs] = pooled
            else:
                _consume(idxs, pooled)
            del pooled
            gc.collect()

    t_bias = compute_target_3di_bias_u8(t_offsets, t_aa, t_3di, MAT3DI_NATS)
    if _tm_enc is not None and _tok_out is not None:
        _tok_out['t_p3_vq'] = t_p3_vq
        _tok_out['t_tok_pq4'] = t_tok_pq4
        _tok_out['t_tok_bias'] = _tm_enc.compute_target_tok_bias_u8(t_offsets, t_aa, t_tok_pq4)
        _tok_out['t_tau'] = compute_tau_batch_cpu(t_offsets, t_aa, True)
        if t_pq_mid is not None:
            _tok_out['t_pq_mid'] = t_pq_mid
    return names, t_offsets, t_aa, t_3di, t_rvq, t_bias, t_emb_raw


def _block_fingerprint(recs: list[tuple[str, str]], block_aa_limit: int, model_sha256: str) -> str:
    h = hashlib.sha256()
    h.update(f"{len(recs)}|{block_aa_limit}|{model_sha256}|{SCORING_VERSION}|{T_BIAS_MODEL_ID}|".encode("utf-8"))
    for nm, sq in recs:
        h.update(nm.encode("utf-8", errors="ignore"))
        h.update(b":")
        h.update(sq.encode("utf-8", errors="ignore"))
        h.update(b";")
    return h.hexdigest()[:24]


def _product_stage(models, own, peak, emb, m, fn, *args, **kwargs):
    """Do not overlap a large distance product and a reloadable encoder."""
    device = models.device
    if fn is encode_pq60 and hasattr(models.runner, 'product_codes'):
        return models.runner.product_codes(emb, *args, **kwargs)
    if peak is None or models.runner is None:
        return fn(emb, *args, device=device, **kwargs)
    xp = backend(device)
    need = pq_workspace(emb.shape, m, fit=fn is fit_pq60)
    free = xp.cuda.mem_get_info(device)[0]
    spent = xp.cuda.memory_allocated(device)
    park = getattr(models, 'park_runner', None)
    if park is not None and (need > free or (own and need > max(0, peak - spent))):
        park()
    try:
        return fn(emb, *args, device=device, **kwargs)
    except xp.cuda.OutOfMemoryError:
        if park is None or not park():
            raise
    xp.cuda.empty_cache()
    return fn(emb, *args, device=device, **kwargs)


def index(
    target_fasta: str | Path,
    out_dir: str | Path,
    model_dir: str | Path | None = None,
    device: str = "auto",
    models: ParallaxModels | None = None,
    block_aa_limit: int = DEFAULT_BLOCK_AA_LIMIT,
    encode_chunk: int = 8192,
    resume: bool = False,
    quiet: bool = False,
    emb_center_mean: np.ndarray | None = None,
    *, _replicas=(),
) -> ParallaxIndex:
    """Stream-build a block-sharded mmap PARALLAX v2 index (5 B/res + 60 B/target PQ-60, zero persistent CSR).

    When `resume=True`, completed blocks whose content fingerprint, `block_aa_limit`, and model
    SHA-256 match the current inputs can be skipped. With fixed calibration a compatible
    packed encoder can also reuse identical rows across files, including after changing
    the block size. The encoder and both codebooks evaluate each sequence
    with an operation order independent of the surrounding records.
    Other records are recomputed in full, in the new canonical order. An older
    index without per-block checksums is read normally but rebuilt on its first
    resume. For caller-owned encoders, model_sha256 must identify the weights.
    """
    from . import _index_cards, _index_reuse

    t0 = time.perf_counter()
    owns_model = models is None
    if owns_model:
        models = ParallaxModels(model_dir=model_dir, device=device, quiet=quiet)
    xp = backend(models.device)
    gpu = str(models.device).startswith('cuda') and xp.cuda.is_available()
    encode_peak = 0 if gpu else None
    out = Path(out_dir)
    blocks_root = out / "blocks"
    blocks_root.mkdir(parents=True, exist_ok=True)

    t_emb_mean_p = out / "t_emb_mean.npy"
    pq_cb_p = out / "pq_centroids.npy"
    d, fixed_center, fixed_book = _index_reuse.globals_for(models, emb_center_mean)
    pq_m = pq_m_for_dim(d)
    learned = fixed_center is None or fixed_book is None
    t_emb_mean = pq_centroids = None
    if resume:
        t_emb_mean, pq_centroids = _index_reuse.load_globals(
            out, models.model_sha256, block_aa_limit, d, fixed_center, fixed_book,
        )
    can_resume = t_emb_mean is not None

    block_id = 0
    total_targets = 0
    total_aa = 0
    key, lend = _index_reuse.recipe(
        models, encode_chunk, _sha256_file, (fixed_center is not None, fixed_book is not None), owns_model,
    )
    _tm_idx = getattr(models, "tok_manifold", None)
    _runner_idx = getattr(models, "runner", None)
    if _runner_idx is None and hasattr(models, "acquire_runner"):
        try:
            _runner_idx = models.acquire_runner()
        except Exception:
            _runner_idx = None
    _need_tok_idx = bool(_tm_idx is not None and _tm_idx.supports_runner(_runner_idx))

    def _flush_block(bid: int, recs_ord: list[tuple[str, str]], titles_ord: list[str] | None = None):
        nonlocal t_emb_mean, pq_centroids, total_targets, total_aa, encode_peak, can_resume
        bdir = blocks_root / f"b{bid:04d}"
        done_p = bdir / ".done"
        fp = _block_fingerprint(recs_ord, block_aa_limit, models.model_sha256)
        previous = None
        if can_resume:
            meta, previous = _index_reuse.resume_block(
                bdir, history, recs_ord, fp, lend=lend,
            )
            if meta is not None:
                total_targets += int(meta["n_targets"])
                total_aa += int(meta["total_aa"])
                if not quiet:
                    print(f"[parallax] Resuming: skipping verified block b{bid:04d} ({meta['n_targets']:,} seqs)", file=sys.stderr, flush=True)
                return
            if bid == 0 and learned:
                # An unverified first block invalidates every dependent code.
                t_emb_mean = pq_centroids = None
                can_resume = False
        bdir.mkdir(parents=True, exist_ok=True)
        done_p.unlink(missing_ok=True)
        if gpu:
            initial_peak = xp.cuda.max_memory_allocated(models.device)

        def after_encode():
            nonlocal encode_peak
            if gpu:
                # A previous job's high-water mark does not imply free memory.
                current = xp.cuda.max_memory_allocated(models.device)
                observed = current if current > initial_peak else xp.cuda.memory_allocated(models.device)
                encode_peak = max(encode_peak, observed)
                net = getattr(getattr(models.runner, 'model', None), 'backbone', None)
                if hasattr(net, 'release_turbo_scratch'):
                    net.release_turbo_scratch()

        def consume(ids, rows):
            after_encode()
            tile = np.array(rows, dtype=np.float32, order="C", copy=True)
            _center_rows(tile, t_emb_mean)
            t_pq[start + ids] = _product_stage(models, owns_model, encode_peak, tile, pq_m,
                                                encode_pq60, pq_centroids)

        if t_emb_mean is None and fixed_center is not None:
            t_emb_mean = np.array(fixed_center, dtype=np.float32, copy=True)
            np.save(t_emb_mean_p, t_emb_mean)
        if pq_centroids is None and fixed_book is not None:
            pq_centroids = np.array(fixed_book, dtype=np.float32, copy=True)
            np.save(pq_cb_p, pq_centroids)
        # Only the block used for calibration needs to retain the training
        # embeddings. Subsequent blocks use this same product tile by tile.
        t_pq = np.empty((len(recs_ord), pq_m), dtype=np.uint8)
        if hasattr(models.runner, 'product_codes'):
            stream = t_emb_mean is not None and pq_centroids is not None and gpu
        else:
            from .quantize import _cuda_assignment
            stream = t_emb_mean is not None and pq_centroids is not None and gpu and _cuda_assignment() is not None
        # A refresh reads the prior generation before opening any replacement
        # file. A learned calibration needs all its original training data.
        # Otherwise the final output columns stream in encoder order.
        n = len(recs_ord)
        step = n if previous is not None or not stream else encode_chunk
        t_offsets = np.zeros(n + 1, dtype=np.int64)
        names = []
        counts = np.zeros(20, dtype=np.int64)
        total = sum(len(seq) for _, seq in recs_ord)
        t_tau_arr = None
        t_pq_mid_arr = None
        has_tok_written = False
        workers = replicas if stream and previous is None else ()
        for start, future in _index_cards.chunks(recs_ord, max(1, step), workers):
            if future is None:
                region = slice(start, start + step)
                _chunk_tok: dict = {}
                group, offsets, aa, labels, codes, bias, t_emb_raw = _encode_target_block(
                    recs_ord[region], models, encode_chunk, _already_sorted=True, _reuse=previous,
                    _consume=consume if stream else None, _tok_out=_chunk_tok,
                )
            else:
                (group, offsets, aa, labels, codes, bias, t_emb_raw), _chunk_tok = future.result()
                consume(np.arange(len(group), dtype=np.int64), t_emb_raw)
            names.extend(group)
            t_offsets[start + 1:start + len(offsets)] = t_offsets[start] + offsets[1:]
            counts += background(labels)
            if "t_p3_vq" in _chunk_tok:
                has_tok_written = True
                if t_tau_arr is None:
                    t_tau_arr = np.empty(n, dtype=np.float32)
                t_tau_arr[start : start + len(group)] = _chunk_tok["t_tau"]
                if "t_pq_mid" in _chunk_tok:
                    if t_pq_mid_arr is None:
                        t_pq_mid_arr = np.empty((n, _chunk_tok["t_pq_mid"].shape[1]), dtype=np.uint8)
                    t_pq_mid_arr[start : start + len(group)] = _chunk_tok["t_pq_mid"]
                _residue_columns(
                    bdir, total, start == 0,
                    (aa, labels, codes, bias, _chunk_tok["t_p3_vq"], _chunk_tok["t_tok_pq4"], _chunk_tok["t_tok_bias"]),
                    names=("t_aa", "t_3di", "t_rvq", "t_bias", "t_p3_vq", "t_tok_pq4", "t_tok_bias"),
                )
            else:
                _residue_columns(bdir, total, start == 0, (aa, labels, codes, bias))
            _chunk_tok.clear()
            del aa, labels, codes, bias
        if t_offsets[-1] != total or len(names) != n:
            raise ValueError("Encoded record boundaries do not match the canonical input")
        if not stream:
            after_encode()
            if t_emb_mean is None:
                acc64 = np.zeros(d, dtype=np.float64)
                for cs in range(0, len(t_emb_raw), 16384):
                    acc64 += t_emb_raw[cs : cs + 16384].sum(axis=0, dtype=np.float64)
                t_emb_mean = (acc64 / max(1, len(t_emb_raw))).astype(np.float32)
                np.save(t_emb_mean_p, t_emb_mean)
            _center_rows(t_emb_raw, t_emb_mean)
            if pq_centroids is None:
                canon_ord = np.arange(len(recs_ord), dtype=np.int64)
                pq_centroids = _product_stage(models, owns_model, encode_peak, t_emb_raw, pq_m,
                                              fit_pq60, canon_order=canon_ord)
                np.save(pq_cb_p, pq_centroids)
            t_pq = _product_stage(models, owns_model, encode_peak, t_emb_raw, pq_m,
                                  encode_pq60, pq_centroids)
        if previous is not None:
            t_pq[previous.hit] = previous.pooled[previous.hit]
            del previous
        np.save(bdir / "t_offsets.npy", t_offsets)
        np.save(bdir / "t_pq.npy", t_pq)
        if has_tok_written and t_tau_arr is not None:
            np.save(bdir / "t_tau.npy", t_tau_arr)
        if has_tok_written and t_pq_mid_arr is not None:
            np.save(bdir / "t_pq_mid.npy", t_pq_mid_arr)
        (bdir / "names.txt").write_text("\n".join(names) + ("\n" if names else ""))
        _t_out = [sanitize_tsv_text(t) for t in titles_ord] if (titles_ord is not None and len(titles_ord) == len(names)) else names
        (bdir / "titles.txt").write_text("\n".join(_t_out) + ("\n" if _t_out else ""))
        b_aa = int(t_offsets[-1])
        bg3_counts = counts.tolist()
        _bmeta_d = {
            "block_id": bid, "n_targets": len(names), "total_aa": b_aa,
            "block_aa_limit": int(block_aa_limit), "model_sha256": models.model_sha256,
            "fingerprint": fp, "t_bias_model": T_BIAS_MODEL_ID, "bg3_counts": bg3_counts,
        }
        if has_tok_written and _tm_idx is not None:
            _bmeta_d["tok_manifold"] = getattr(_tm_idx, "format_id", "univ_tok_p3_v2")
        (bdir / "block_meta.json").write_text(json.dumps(_bmeta_d, indent=2))
        done_p.write_text(_index_reuse.marker(bdir, key, _sha256_file))
        total_targets += len(names)
        total_aa += b_aa
        if not quiet:
            print(f"[parallax] Wrote block b{bid:04d}: {len(names):,} targets, {b_aa:,} AA ({time.perf_counter() - t0:.1f}s)", file=sys.stderr, flush=True)
        del t_offsets, t_emb_raw, t_pq, names
        gc.collect()

    with _index_cards.replicas(_replicas, getattr(models, 'model_dir', None), encode_chunk, key, lend) as replicas, \
            _index_reuse.History(blocks_root, key if can_resume else None, _sha256_file, require_tok=_need_tok_idx) as history:
        if _canonical_index.iter_canonical_target_blocks is not _DEFAULT_ITER_CANONICAL_BLOCKS:
            for bid, recs_ord in _canonical_index.iter_canonical_target_blocks(
                target_fasta, block_aa_limit, iter_sequences,
            ):
                _flush_block(bid, recs_ord, None)
                block_id = bid + 1
        else:
            _seq_src = (
                iter_sequences_with_titles
                if iter_sequences is _DEFAULT_ITER_SEQUENCES
                else (lambda _p: ((nm, sq, nm) for nm, sq in iter_sequences(_p)))
            )
            for bid, recs_with_t in _canonical_index.iter_canonical_target_blocks_with_titles(
                target_fasta, block_aa_limit, _seq_src,
            ):
                _flush_block(bid, [(r[0], r[1]) for r in recs_with_t], [r[2] for r in recs_with_t])
                block_id = bid + 1

    # Remove stale higher-numbered blocks if overwriting a larger index in place
    for old_b in sorted(blocks_root.glob("b*")):
        if old_b.is_dir() and int(old_b.name[1:]) >= block_id:
            shutil.rmtree(old_b)
    for stale_prev in sorted(blocks_root.glob(".previous-*")):
        if stale_prev.is_dir():
            shutil.rmtree(stale_prev)

    manifest = {
        "format_version": 2,
        "scoring_version": SCORING_VERSION,
        "t_bias_model": T_BIAS_MODEL_ID,
        "t_conf_packed": True,
        "n_blocks": block_id,
        "total_targets": total_targets,
        "total_aa": total_aa,
        "pq_m": pq_m,
        "block_aa_limit": int(block_aa_limit),
        "model_sha256": models.model_sha256,
        **({"tok_manifold": getattr(_tm_idx, "format_id", "univ_tok_p3_v2")} if (_need_tok_idx and _tm_idx is not None) else {}),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if not quiet:
        print(f"[parallax] Indexed {total_targets:,} targets ({total_aa:,} AA) across {block_id} block(s) in {time.perf_counter() - t0:.1f}s -> {out}", file=sys.stderr, flush=True)
    return ParallaxIndex(out)


def _longest_orf_len(fa: np.ndarray) -> int:
    """Length (in codons) of the longest uninterrupted stop-free open reading frame in `fa`."""
    n = int(len(fa))
    if n == 0:
        return 0
    stops = np.flatnonzero(fa == STOP_IDX)
    if len(stops) == 0:
        return n
    best = int(stops[0])
    if len(stops) > 1:
        gaps = stops[1:] - stops[:-1] - 1
        gmax = int(gaps.max())
        if gmax > best:
            best = gmax
    tail = int(n - 1 - stops[-1])
    return tail if tail > best else best


def _active_shadow_frames_6(frames_6: list[np.ndarray], p_stop: float) -> list[bool]:
    """Parameter-free intrinsic non-coding shadow-frame filter (100% whole-frame unsplit)."""
    n_cod = max((len(fa) for fa in frames_6), default=0)
    if n_cod < 4 or p_stop <= 0.0 or p_stop >= 1.0:
        return [True] * len(frames_6)
    uninterrupted = [len(fa) for fa in frames_6 if len(fa) >= 4 and not np.any(fa[:-1] == STOP_IDX)]
    if not uninterrupted:
        return [True] * len(frames_6)
    l_star = max(uninterrupted)
    neg_ln = -math.log(1.0 - p_stop)
    if (float(l_star) * neg_ln) <= math.log(6.0 * float(n_cod)):
        return [True] * len(frames_6)
    shadow_max_ln = math.log(6.0 * (1.0 + 5.0 * float(n_cod) * p_stop))
    keep = []
    for fa in frames_6:
        if len(fa) < 3:
            keep.append(False)
        elif not np.any(fa[:-1] == STOP_IDX):
            keep.append(True)
        else:
            keep.append((float(_longest_orf_len(fa)) * neg_ln) > shadow_max_ln)
    return keep if any(keep) else [True] * len(frames_6)



def _dual_boundary_transframe_viterbi_stitch(
    Nq: int,
    s_aa_list: list[np.ndarray],
    s_offsets: np.ndarray,
    win_by_si: list[list[tuple[int, int, int]]],
    q_3di_flat: np.ndarray,
    q_conf_flat: np.ndarray,
    q_3di_prof_flat: np.ndarray | None,
    q_z_i8_flat: np.ndarray | None,
    q_encoded_mask: np.ndarray,
    win_pooled: np.ndarray,
    win_frame_conf: np.ndarray,
    need_3di_prof: bool,
    need_pooled: bool,
    p_stop: float,
    runner_q,
    tm_q,
    models: ParallaxModels,
    win_mid_pooled: np.ndarray | None = None,
    q_dm_i8_flat: np.ndarray | None = None,
    q_dp_i8_flat: np.ndarray | None = None,
) -> int:
    """Zero-constant intrinsic 3-state Viterbi dual-boundary trans-frame coding stitcher.

    Operates window-by-window (each window <= WINDOW_SIZE_NT) with zero target-database access:
      - Sense codon log-odds: -ln(1 - p_stop) + H(pi_0) * phi_Q(c)
      - Internal stop hazard: 2 * ln(p_stop)
      - Frame-switch penalty: -CALIBRATED_FS
    For every window lacking an uninterrupted stop-free frame, reconstructs both the late-switch
    Viterbi path (switching at the outgoing frame's stop/drop) and the early-switch path (entering
    each incoming frame right after its preceding stop codon), encodes them through ProstT5, and
    accepts only when mean zero-centered foldability strictly exceeds both the raw single-frame path
    and any uninterrupted ORF covering the locus-matched opposite-strand interval (100% revcomp-invariant).
    Accepted late and early paths populate their distinct, non-colliding reading-frame slots across
    every frameshift overlap zone so Gotoh DP transitions at the true frameshift coordinate.
    """
    if not need_3di_prof or runner_q is None or p_stop <= 0.0 or p_stop >= 1.0:
        return 0
    mu_rev = float(tm_q.mu_conf_rev) if tm_q is not None else 0.454634
    c_cal = float(getattr(models, "c_cal", 0.6826) or 0.6826)
    denom_phi = max(1e-6, c_cal - mu_rev)
    sense_bonus = -math.log(max(1e-9, 1.0 - p_stop))
    stop_hazard = 2.0 * math.log(max(1e-6, p_stop))
    fs_pen = float(CALIBRATED_FS)
    h_info = float(H_3DI_SHANNON)

    def _window_opp_unint_phi(si_opp: int, c0_opp: int, c1_opp: int) -> float:
        a_opp = s_aa_list[si_opp]
        L_opp = len(a_opp)
        s0_opp = int(s_offsets[si_opp])
        w0_o = max(0, min(L_opp, c0_opp))
        w1_o = max(w0_o, min(L_opp, c1_opp))
        M_o = (w1_o - w0_o) // 3
        if M_o < 3:
            return 0.0
        best_phi = 0.0
        for ph in range(3):
            fa_o = a_opp[w0_o + ph : w0_o + ph + 3 * M_o : 3]
            if not np.any(fa_o[:-1] == STOP_IDX):
                sl_o = slice(s0_opp + w0_o + ph, s0_opp + w0_o + ph + 3 * M_o, 3)
                cf_o = q_conf_flat[sl_o].astype(np.float64)
                enc_o = q_encoded_mask[sl_o] > 0
                ph_o = np.where(enc_o & (fa_o < 20), np.clip((cf_o - mu_rev) / denom_phi, 0.0, 1.0), 0.0)
                best_phi = max(best_phi, float(np.mean(ph_o)))
        return best_phi

    cand_meta = []
    cand_seqs: list[np.ndarray] = []
    for si in range(2 * Nq):
        a = s_aa_list[si]
        L = len(a)
        s0 = int(s_offsets[si])
        for wi, w0, wl in win_by_si[si]:
            M = wl // 3
            if M < 3:
                continue
            aa3 = np.empty((3, M), dtype=np.uint8)
            phi3 = np.zeros((3, M), dtype=np.float64)
            has_u = False
            for ph in range(3):
                fa = a[w0 + ph : w0 + ph + 3 * M : 3]
                aa3[ph] = fa
                if not np.any(fa[:-1] == STOP_IDX):
                    has_u = True
                    break
                sl = slice(s0 + w0 + ph, s0 + w0 + ph + 3 * M, 3)
                cf_p = q_conf_flat[sl].astype(np.float64)
                enc_p = q_encoded_mask[sl] > 0
                phi3[ph] = np.where(enc_p & (fa < 20), np.clip((cf_p - mu_rev) / denom_phi, 0.0, 1.0), 0.0)
            if has_u:
                continue

            em = np.where(aa3 == STOP_IDX, stop_hazard, np.where(aa3 < 20, sense_bonus + h_info * phi3, 0.0))
            from ._host_arrays import frame_path
            picked = frame_path(em, fs_pen)
            if picked is None:
                dp_v = np.zeros(3, dtype=np.float64)
                bt_v = np.zeros((M, 3), dtype=np.uint8)
                for k in range(M):
                    best_prev = int(np.argmax(dp_v))
                    sw_val = dp_v[best_prev] - fs_pen
                    new_dp = np.empty(3, dtype=np.float64)
                    for p in range(3):
                        if dp_v[p] >= sw_val:
                            new_dp[p] = dp_v[p] + em[p, k]
                            bt_v[k, p] = p
                        else:
                            new_dp[p] = sw_val + em[p, k]
                            bt_v[k, p] = best_prev
                    dp_v = new_dp
                end_p = int(np.argmax(dp_v))
                if dp_v[end_p] <= fs_pen:
                    continue

                path_late = np.empty(M, dtype=np.int64)
                cur_p = end_p
                for k in range(M - 1, -1, -1):
                    path_late[k] = cur_p
                    cur_p = int(bt_v[k, cur_p])
            else:
                value, path_late = picked
                if value <= fs_pen:
                    continue
            sw_indices = np.flatnonzero(path_late[1:] != path_late[:-1]) + 1
            if len(sw_indices) < 1:
                continue

            ks = np.arange(M, dtype=np.int64)
            st_late = aa3[path_late, ks]
            st_late_clean = np.where(st_late < 20, st_late, np.uint8(UNK_IDX))
            raw_phi_late = float(np.mean(phi3[path_late, ks]))
            opp_u_phi = _window_opp_unint_phi(si ^ 1, L - (w0 + wl), L - w0)
            if not (max(raw_phi_late, opp_u_phi) < 1.0 - 1e-9):
                continue
            dom_ph = int(np.argmax(np.bincount(path_late, minlength=3)))

            path_early = path_late.copy()
            prev_bound = 0
            for k_r in sw_indices.tolist():
                p_in = int(path_late[k_r])
                k_e = k_r
                while k_e > prev_bound + 1 and aa3[p_in, k_e - 1] < 20:
                    k_e -= 1
                if k_e < k_r:
                    path_early[k_e:k_r] = p_in
                prev_bound = k_r

            i_late = len(cand_seqs)
            cand_seqs.append(st_late_clean)
            i_early = -1
            sense_early = None
            if not np.array_equal(path_early, path_late):
                st_early = aa3[path_early, ks]
                sense_early = st_early < 20
                i_early = len(cand_seqs)
                cand_seqs.append(np.where(sense_early, st_early, np.uint8(UNK_IDX)))
            cand_meta.append((
                si, s0 + w0, wi, M, path_late, st_late < 20, raw_phi_late, opp_u_phi, dom_ph,
                i_late, i_early, path_early, sense_early,
            ))

    if not cand_seqs:
        return 0

    tok_d: dict = {}
    tok_kw = (
        {"tok_manifold": tm_q, "tok_out": tok_d, "need_tok_query_z": True, "need_tok_codes": False}
        if tm_q is not None else {}
    )
    _ssb_kw = {}
    if "single_seq_batches" in inspect.signature(runner_q.encode_aa_list).parameters:
        _ssb_kw["single_seq_batches"] = not getattr(runner_q, "packed_independent", False)
    s3_l, _, cf_l, _, pool_l, prof_l = runner_q.encode_aa_list(
        cand_seqs, need_pssm=False, need_pooled=bool(need_pooled),
        need_3di_prof=True, need_top2_conf=True, **_ssb_kw, **tok_kw,
    )
    z_l = tok_d.get("z_i8")
    dm_l = tok_d.get("q_dm_i8")
    dp_l = tok_d.get("q_dp_i8")
    stitched_touched = np.zeros(len(q_conf_flat), dtype=bool)
    n_acc = 0

    for (
        si, base_pos, wi, M, path_late, sense_late, raw_phi_late, opp_u_phi, dom_ph,
        i_late, i_early, path_early, sense_early,
    ) in cand_meta:
        cf_late = cf_l[i_late]
        phi_late = np.where(sense_late, np.clip((cf_late.astype(np.float64) - mu_rev) / denom_phi, 0.0, 1.0), 0.0)
        mean_phi_late = float(np.mean(phi_late))

        mean_phi_early = -1.0
        if i_early >= 0 and sense_early is not None:
            cf_early = cf_l[i_early]
            phi_early = np.where(sense_early, np.clip((cf_early.astype(np.float64) - mu_rev) / denom_phi, 0.0, 1.0), 0.0)
            mean_phi_early = float(np.mean(phi_early))

        gate_floor = max(raw_phi_late, opp_u_phi)
        if not (max(mean_phi_late, mean_phi_early) > gate_floor):
            continue
        n_acc += 1
        ks = np.arange(M, dtype=np.int64)

        if mean_phi_late > gate_floor:
            g_late_all = base_pos + path_late + 3 * ks
            upd_l = sense_late & ((~stitched_touched[g_late_all]) | (cf_late > q_conf_flat[g_late_all]))
            g_late = g_late_all[upd_l]
            stitched_touched[g_late] = True
            q_encoded_mask[g_late] = 1
            q_3di_flat[g_late] = s3_l[i_late][upd_l]
            q_conf_flat[g_late] = cf_late[upd_l]
            if q_3di_prof_flat is not None and prof_l is not None:
                q_3di_prof_flat[g_late] = prof_l[i_late][upd_l]
            if q_z_i8_flat is not None and z_l is not None:
                q_z_i8_flat[g_late] = z_l[i_late][upd_l]
            if q_dm_i8_flat is not None and dm_l is not None:
                q_dm_i8_flat[g_late] = dm_l[i_late][upd_l]
            if q_dp_i8_flat is not None and dp_l is not None:
                q_dp_i8_flat[g_late] = dp_l[i_late][upd_l]

        if i_early >= 0 and sense_early is not None and mean_phi_early > gate_floor:
            cf_early = cf_l[i_early]
            g_early_all = base_pos + path_early + 3 * ks
            upd_e = sense_early & ((~stitched_touched[g_early_all]) | (cf_early > q_conf_flat[g_early_all]))
            g_early = g_early_all[upd_e]
            stitched_touched[g_early] = True
            q_encoded_mask[g_early] = 1
            q_3di_flat[g_early] = s3_l[i_early][upd_e]
            q_conf_flat[g_early] = cf_early[upd_e]
            if q_3di_prof_flat is not None and prof_l is not None:
                q_3di_prof_flat[g_early] = prof_l[i_early][upd_e]
            if q_z_i8_flat is not None and z_l is not None:
                q_z_i8_flat[g_early] = z_l[i_early][upd_e]
            if q_dm_i8_flat is not None and dm_l is not None:
                q_dm_i8_flat[g_early] = dm_l[i_early][upd_e]
            if q_dp_i8_flat is not None and dp_l is not None:
                q_dp_i8_flat[g_early] = dp_l[i_early][upd_e]

        if need_pooled and pool_l is not None and wi < len(win_pooled):
            pick_i = i_early if (i_early >= 0 and mean_phi_early > mean_phi_late) else i_late
            pick_s = sense_early if (pick_i == i_early and sense_early is not None) else sense_late
            win_pooled[wi, dom_ph] = pool_l[pick_i]
            mp_l = tok_d.get("mid_pooled")
            if win_mid_pooled is not None and mp_l is not None and wi < len(win_mid_pooled):
                win_mid_pooled[wi, dom_ph] = mp_l[pick_i]
            cf_ms = float(cf_l[pick_i][pick_s].mean()) if np.any(pick_s) else 0.0
            win_frame_conf[wi, dom_ph] = max(float(win_frame_conf[wi, dom_ph]), cf_ms)
    return n_acc


_DNA_BASE_LUT = np.full(256, 4, dtype=np.uint8)
_DNA_BASE_LUT[ord("A")] = _DNA_BASE_LUT[ord("a")] = 0
_DNA_BASE_LUT[ord("C")] = _DNA_BASE_LUT[ord("c")] = 1
_DNA_BASE_LUT[ord("G")] = _DNA_BASE_LUT[ord("g")] = 2
_DNA_BASE_LUT[ord("T")] = _DNA_BASE_LUT[ord("t")] = _DNA_BASE_LUT[ord("U")] = _DNA_BASE_LUT[ord("u")] = 3


def _encode_queries(
    recs: list[tuple[str, str]], models: ParallaxModels, genetic_code: int = 1,
    need_3di_prof: bool = True, need_pooled: bool = False, want_tok: bool = True,
    tok_manifold_override=None,
) -> dict:
    """Single-pass query encoding for arbitrary DNA/RNA lengths & NCBI genetic code."""
    Nq = len(recs)
    q_names = [nm for nm, _ in recs]
    q_nt_lens = np.array([len(seq) for _, seq in recs], dtype=np.int32)
    q_dna_offsets = np.zeros(Nq + 1, dtype=np.int64)
    if Nq > 0:
        np.cumsum(q_nt_lens, out=q_dna_offsets[1:])
    q_dna_flat = np.empty(int(q_dna_offsets[-1]), dtype=np.uint8)
    s_aa_list = []
    for qi_d, (_, seq) in enumerate(recs):
        _, f_aa, _, r_aa = dna_to_2strand_codons(seq, genetic_code=genetic_code)
        s_aa_list.append(f_aa)
        s_aa_list.append(r_aa)
        if seq:
            sb = np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)
            q_dna_flat[int(q_dna_offsets[qi_d]) : int(q_dna_offsets[qi_d + 1])] = _DNA_BASE_LUT[sb]

    Ns = 2 * Nq
    s_offsets = np.zeros(Ns + 1, dtype=np.int64)
    s_lens = np.array([len(a) for a in s_aa_list], dtype=np.int32)
    if Ns > 0:
        np.cumsum(s_lens, out=s_offsets[1:])
    tot = int(s_offsets[-1])

    wq_i = []; wq_o = []; wq_l = []
    win_by_si: list[list[tuple[int, int, int]]] = [[] for _ in range(Ns)]
    for si in range(Ns):
        L = int(s_lens[si])
        if L < 9:
            continue
        if L <= WINDOW_SIZE_NT:
            wi = len(wq_i)
            wq_i.append(si); wq_o.append(0); wq_l.append(L)
            win_by_si[si].append((wi, 0, L))
        else:
            pos = 0
            while pos < L:
                wlen = min(WINDOW_SIZE_NT, L - pos)
                if wlen >= 9:
                    wi = len(wq_i)
                    wq_i.append(si); wq_o.append(pos); wq_l.append(wlen)
                    win_by_si[si].append((wi, pos, wlen))
                if pos + WINDOW_SIZE_NT >= L:
                    break
                pos += WINDOW_STEP_NT

    W = len(wq_i)
    q_aa_flat = np.empty(tot, dtype=np.uint8)
    q_3di_flat = np.full(tot, 20, dtype=np.uint8)
    q_conf_flat = np.zeros(tot, dtype=np.float32)
    q_encoded_mask = np.zeros(tot, dtype=np.uint8)
    win_pooled = np.zeros((W, 3, getattr(models, 'hidden_size', getattr(models.runner, 'hidden_size', 1024))), dtype=np.float32) if need_pooled else np.empty((0, 3, 1), dtype=np.float32)

    codon_table = get_codon_table(genetic_code)
    p_stop = float(np.sum(codon_table == STOP_IDX)) / 64.0
    want_neural = bool(need_3di_prof or need_pooled)

    fr_aa = []; fr_meta = []; fr_spans = []
    for qi in range(Nq):
        frames_6 = []; meta_6 = []
        for s_loc in (0, 1):
            si = 2 * qi + s_loc
            a = s_aa_list[si]; L = len(a)
            s0 = int(s_offsets[si])
            if L > 0:
                q_aa_flat[s0 : s0 + L] = a
            for ph in range(3):
                fa = a[ph::3] if L > ph else np.empty(0, dtype=np.uint8)
                frames_6.append(fa)
                meta_6.append((si, s0, ph, fa))
        if not want_neural:
            continue
        keep_6 = _active_shadow_frames_6(frames_6, p_stop)
        for keep_f, (si, s0, ph, fa) in zip(keep_6, meta_6):
            if keep_f and len(fa) >= 3:
                fr_aa.append(fa)
                fr_meta.append((s0, ph, len(fa)))
                spans = []
                for wi, w0, wl in win_by_si[si]:
                    w1 = w0 + wl
                    a0 = max(0, (w0 - ph + 2) // 3)
                    a1 = max(a0, (w1 - ph + 2) // 3)
                    if a1 > a0:
                        spans.append((wi * 3 + ph, a0, a1))
                fr_spans.append(spans)

    q_3di_prof_flat = np.zeros((tot, 20), dtype=np.int8) if need_3di_prof else None
    _runner_q = (models.acquire_runner() if hasattr(models, 'acquire_runner') else models.runner) if (fr_aa and want_neural) else None
    _tm_q_raw = (tok_manifold_override if tok_manifold_override is not None else getattr(models, "tok_manifold", None)) if (need_3di_prof and want_tok) else None
    _tm_q = _tm_q_raw if (_tm_q_raw is not None and _runner_q is not None and _tm_q_raw.supports_runner(_runner_q)) else None
    q_z_i8_flat = np.zeros((tot, 64), dtype=np.int8) if _tm_q is not None else None
    _sym_q = bool(_tm_q is not None and getattr(_tm_q, "is_dual_depth", False))
    q_dm_i8_flat = np.zeros((tot, 20), dtype=np.int8) if _sym_q else None
    q_dp_i8_flat = np.zeros((tot, 20), dtype=np.int8) if _sym_q else None
    win_mid_pooled = None
    win_frame_conf = np.zeros((W, 3), dtype=np.float32) if need_pooled else np.empty((0, 3), dtype=np.float32)
    if fr_aa and want_neural:
        spans_arg = fr_spans if need_pooled else None
        nsub_arg = (W * 3) if need_pooled else 0
        _q_tok_d: dict = {}
        if need_3di_prof:
            if _tm_q is not None:
                import inspect as _insp
                _q_tok_kw = {"tok_manifold": _tm_q, "tok_out": _q_tok_d, "need_tok_query_z": True, "need_tok_codes": False}
                if "tok_c_cal" in _insp.signature(_runner_q.encode_aa_list).parameters:
                    _q_tok_kw["tok_c_cal"] = float(getattr(models, "c_cal", 0.6901))
            else:
                _q_tok_kw = {}
            s3_t1, _, cf_l, _, sub_res, prof_l = _runner_q.encode_aa_list(
                fr_aa, need_pssm=False, need_pooled=False,
                sub_spans=spans_arg, n_sub_out=nsub_arg,
                need_3di_prof=True, need_top2_conf=True, **_q_tok_kw,
            )
        else:
            s3_t1, _, cf_l, _, sub_res = (models.acquire_runner() if hasattr(models, 'acquire_runner') else models.runner).encode_aa_list(
                fr_aa, need_pssm=False, need_pooled=False,
                sub_spans=spans_arg, n_sub_out=nsub_arg,
                need_top2_conf=False,
            )
            prof_l = None
        _zl = _q_tok_d.pop('z_i8', None)
        _dml = _q_tok_d.pop('q_dm_i8', None)
        _dpl = _q_tok_d.pop('q_dp_i8', None)
        for k, (s0, ph, fl) in enumerate(fr_meta):
            sl = slice(s0 + ph, s0 + ph + 3 * fl, 3)
            q_encoded_mask[sl] = 1
            q_3di_flat[sl] = s3_t1[k]
            if need_3di_prof:
                q_conf_flat[sl] = cf_l[k]
            if prof_l is not None and q_3di_prof_flat is not None:
                q_3di_prof_flat[sl] = prof_l[k]
            if q_z_i8_flat is not None and _zl is not None:
                q_z_i8_flat[sl] = _zl[k]
            if q_dm_i8_flat is not None and _dml is not None:
                q_dm_i8_flat[sl] = _dml[k]
            if q_dp_i8_flat is not None and _dpl is not None:
                q_dp_i8_flat[sl] = _dpl[k]
        del s3_t1, prof_l, _zl, _dml, _dpl
        if need_pooled and not need_3di_prof:
            for spans_k in fr_spans:
                for sub_i, _, _ in spans_k:
                    win_frame_conf.reshape(-1)[sub_i] = 1.0
        if need_pooled and sub_res is not None:
            _, sub_p, _ = sub_res
            _hd_q = getattr(models, 'hidden_size', getattr(models.runner, 'hidden_size', 1024))
            win_pooled = sub_p.reshape(W, 3, _hd_q)
            if 'mid_sub_pooled' in _q_tok_d and len(_q_tok_d['mid_sub_pooled']) == W * 3:
                win_mid_pooled = _q_tok_d['mid_sub_pooled'].reshape(W, 3, _hd_q)
            if need_3di_prof:
                fc_flat = np.zeros(W * 3, dtype=np.float32)
                _w_seg_fc = max(1, int(getattr(_tm_q, "half_w_ka", derive_3di_ka_equilibrium(MAT3DI_NATS)[2])))
                for k_f, spans_k in enumerate(fr_spans):
                    cf_arr = cf_l[k_f]
                    aa_arr = fr_aa[k_f]
                    for sub_i, a0, a1 in spans_k:
                        aa_sp = aa_arr[a0:a1]
                        cf_sp = cf_arr[a0:a1]
                        ok_m = aa_sp < 20
                        if not ok_m.any():
                            continue
                        L_sp = len(aa_sp)
                        w_eff_s = min(L_sp, _w_seg_fc)
                        best_mc = 0.0
                        r0 = 0
                        while r0 < L_sp:
                            while r0 < L_sp and not ok_m[r0]:
                                r0 += 1
                            if r0 >= L_sp:
                                break
                            r1 = r0
                            while r1 < L_sp and ok_m[r1]:
                                r1 += 1
                            r_len = r1 - r0
                            vals_r = cf_sp[r0:r1].astype(np.float64)
                            if r_len <= _w_seg_fc:
                                mc_r = float(np.sum(vals_r)) / float(max(1, w_eff_s)) if r_len <= w_eff_s else float(np.mean(vals_r))
                            else:
                                cs_r = np.empty(r_len + 1, dtype=np.float64); cs_r[0] = 0.0
                                np.cumsum(vals_r, out=cs_r[1:])
                                mc_r = float(np.max((cs_r[_w_seg_fc:] - cs_r[:-_w_seg_fc]) / float(_w_seg_fc)))
                            if mc_r > best_mc:
                                best_mc = mc_r
                            r0 = r1
                        fc_flat[sub_i] = float(best_mc)
                win_frame_conf = fc_flat.reshape(W, 3)

    if fr_aa and want_neural and need_3di_prof:
        _dual_boundary_transframe_viterbi_stitch(
            Nq, s_aa_list, s_offsets, win_by_si, q_3di_flat, q_conf_flat, q_3di_prof_flat,
            q_z_i8_flat, q_encoded_mask, win_pooled, win_frame_conf, need_3di_prof, need_pooled,
            p_stop, _runner_q, _tm_q, models, win_mid_pooled=win_mid_pooled,
            q_dm_i8_flat=q_dm_i8_flat, q_dp_i8_flat=q_dp_i8_flat,
        )
    return {
        "q_names": q_names, "q_nt_lens": q_nt_lens, "s_lens": s_lens,
        "q_dna_offsets": q_dna_offsets, "q_dna_flat": q_dna_flat,
        "s_offsets": s_offsets, "q_aa": q_aa_flat, "q_3di": q_3di_flat, "q_conf": q_conf_flat,
        "q_3di_prof": q_3di_prof_flat, "q_encoded_mask": q_encoded_mask, "_q_z_i8": q_z_i8_flat,
        "_q_dm_i8": q_dm_i8_flat, "_q_dp_i8": q_dp_i8_flat,
        "win_q_idx": np.array(wq_i, dtype=np.int32),
        "win_q_off": np.array(wq_o, dtype=np.int32),
        "win_q_len": np.array(wq_l, dtype=np.int32),
        "win_pooled": win_pooled,
        "win_mid_pooled": win_mid_pooled,
        "win_frame_conf": win_frame_conf,
    }


def _filter_windows_evalue(h: _compact.Windows | None, max_ev: float) -> _compact.Windows | None:
    if h is None:
        return None
    m = h.ev <= float(max_ev)
    if np.all(m):
        return h
    if not np.any(m):
        return None
    return _compact.Windows(
        block=h.block, si=h.si[m], target=h.target[m], off=h.off[m], span=h.span[m],
        ev=h.ev[m], bits=h.bits[m], joint=h.joint[m], trace=h.trace[m],
    )


def _stitch_spliced_exons(
    sp_ex: list[tuple[int, int, int, int, int, int]],
    tb_arr: np.ndarray,
    aln_list,
    row_offset: int,
    t_aa_arr: np.ndarray,
    t_base: int,
) -> tuple[str, str, list[np.ndarray], list[tuple[int, int, str, str, np.ndarray]], int | None, int | None, int | None, int | None]:
    """Single canonical per-exon splice clipper & stitcher shared by _chain_and_emit_chunk and _emit_chunk."""
    q_parts: list[str] = []
    t_parts: list[str] = []
    op_parts: list[np.ndarray] = []
    exon_alns: list[tuple[int, int, str, str, np.ndarray]] = []
    prev_t_end: int | None = None
    first_q0: int | None = None
    last_q1: int | None = None
    first_t0: int | None = None
    last_t1: int | None = None
    for ex_k, (ex_o, _ex_l, _q0s, _q1s, t0_s, t1_s) in enumerate(sp_ex):
        f_i = row_offset + ex_k
        if aln_list is None or not aln_list[f_i][0]:
            continue
        qa_e, ta_e, ops_e = aln_list[f_i]
        ops_arr = np.asarray(ops_e, dtype=np.uint8)
        raw_q0 = int(ex_o) + int(tb_arr[f_i, 0])
        raw_t0 = int(tb_arr[f_i, 2])
        t_lo_keep = t0_s if prev_t_end is None else max(t0_s, prev_t_end + 1)
        q_cur = raw_q0
        t_cur = raw_t0
        q_keep_ch: list[str] = []
        t_keep_ch: list[str] = []
        op_keep: list[int] = []
        kept_q0: int | None = None
        kept_q1 = raw_q0
        kept_t0: int | None = None
        kept_t1 = raw_t0 - 1
        for ci in range(len(qa_e)):
            qc = qa_e[ci]
            tc = ta_e[ci]
            op = int(ops_arr[ci]) if ci < len(ops_arr) else (4 if qc == "-" else (5 if tc == "-" else 1))
            q_step = (2 if op == 2 else (4 if op == 3 else 3)) if qc != "-" else 0
            t_step = 1 if tc != "-" else 0
            in_t = (t_lo_keep <= t_cur <= t1_s) if tc != "-" else (kept_t0 is not None and t_cur <= t1_s)
            if in_t:
                if kept_q0 is None and qc != "-":
                    kept_q0 = q_cur
                if kept_t0 is None and tc != "-":
                    kept_t0 = t_cur
                q_keep_ch.append(qc)
                t_keep_ch.append(tc)
                op_keep.append(op)
                if qc != "-":
                    kept_q1 = q_cur + q_step
                if tc != "-":
                    kept_t1 = t_cur
            q_cur += q_step
            t_cur += t_step
        if not q_keep_ch:
            continue
        qa_k = "".join(q_keep_ch)
        ta_k = "".join(t_keep_ch)
        ops_k = np.asarray(op_keep, dtype=np.uint8)
        if kept_q0 is not None:
            exon_alns.append((kept_q0, kept_q1, qa_k, ta_k, ops_k))
            if first_q0 is None:
                first_q0 = kept_q0
            last_q1 = kept_q1
        if kept_t0 is not None and first_t0 is None:
            first_t0 = kept_t0
        if kept_t1 >= 0:
            last_t1 = kept_t1
        if prev_t_end is not None and kept_t0 is not None and kept_t0 > prev_t_end + 1:
            dt_gap = kept_t0 - prev_t_end - 1
            t_gap_s = "".join(
                AA_ALPHABET[int(v)] if int(v) < 20 else "X"
                for v in t_aa_arr[t_base + prev_t_end + 1 : t_base + kept_t0]
            )
            q_parts.append("-" * dt_gap)
            t_parts.append(t_gap_s)
            op_parts.append(np.full(dt_gap, 4, dtype=np.uint8))
        q_parts.append(qa_k)
        t_parts.append(ta_k)
        op_parts.append(ops_k)
        if kept_t1 >= 0:
            prev_t_end = kept_t1
    return "".join(q_parts), "".join(t_parts), op_parts, exon_alns, first_q0, last_q1, first_t0, last_t1


def _exon_column(h: dict) -> str:
    """Exon blocks of a spliced hit in output coordinates, ``q_lo,q_hi,s_lo,s_hi;...``, or empty."""
    n, minus = int(h["qlen"]), int(h["qstart"]) > int(h["qend"])
    return ";".join(
        "%d,%d,%d,%d" % (*((n - q1 + 1, n - q0) if minus else (q0 + 1, q1)), t0 + 1, t1 + 1)
        for _, _, q0, q1, t0, t1 in h.get("_spliced_exons") or ()
    )


def _spliced_path_totals(exons, boxes, columns):
    """Length, identities, mismatches, gap openings and ends of one spliced alignment.

    ``exons`` are ``(offset, length, q0, q1, t0, t1)`` as in `_stitch_spliced_exons`, ``boxes`` the
    ``[start, stop)`` ranges of their aligned residue pairs in ``columns``. Counts the same columns
    that `_stitch_spliced_exons` writes, without writing them: each exon keeps the target residues
    ``t0..t1`` that an earlier exon has not used, and skipped target residues are one gap.
    """
    q, t, identical, n_ins, n_open = columns
    alen = n_id = n_mm = n_go = 0
    prev_t1 = first_q = last_q = first_t = last_t = None
    gap_open = False  # the last column written is a target residue without a query residue
    for (_, _, _, _, t_lo, t_hi), (a, b) in zip(exons, boxes):
        if a == b:
            continue
        lo = max(t_lo, int(t[a])) if prev_t1 is None else max(t_lo, int(t[a]), prev_t1 + 1)
        hi = min(t_hi, int(t[b - 1]))
        if lo > hi:
            continue
        if prev_t1 is not None and lo > prev_t1 + 1:
            alen += lo - prev_t1 - 1
            n_go += not gap_open
            gap_open = True
        i = a + int(np.searchsorted(t[a:b], lo))
        j = a + int(np.searchsorted(t[a:b], hi, side="right"))  # pairs i..j-1 are kept
        if i == j:
            alen += hi - lo + 1
            n_go += not gap_open
            gap_open = True
        else:
            # Residues inserted after the last kept pair stay only if a later target residue does.
            tail = int(t[j - 1]) < hi
            ins_tail = int(n_ins[j] - n_ins[j - 1]) if tail else 0
            same = int(identical[j] - identical[i])
            n_id += same
            n_mm += (j - i) - same
            alen += (hi - lo + 1) + int(n_ins[j - 1] - n_ins[i]) + ins_tail
            n_go += int(n_open[j - 1] - n_open[i]) + (int(t[i]) > lo and not gap_open) + tail + (ins_tail > 0)
            gap_open = tail
            if first_q is None:
                # A frameshift moves a codon by one base against the codon before it.
                step = int(q[i] - q[i - 1]) % 3 if i > a else 0
                first_q = int(q[i]) + (0, -1, 1)[step]
            last_q = int(q[j - 1]) + 3 + 3 * ins_tail
        first_t = lo if first_t is None else first_t
        prev_t1 = last_t = hi
    return alen, n_id, n_mm, n_go, first_q, last_q, first_t, last_t


def _trace_spliced_exons(tasks, trace_columns, q_offsets, q_aa, t_offsets, t_aa):
    """Path totals of many spliced hits from one batched traceback per channel.

    ``tasks`` are ``(strand, target, joint, exons, traced)`` with ``traced`` the query and target
    interval ``(q0, q1, t0, t1)`` that holds each exon's alignment in this channel. Tracing only that rectangle, within the
    exon's window, gives the same path as the whole window: every cell on the path keeps its score, no
    other cell gains any, and ties are broken in the same order. The last codon can start up to two
    bases before the window ends, so the rectangle must not reach past it.
    """
    totals = [None] * len(tasks)
    for joint in (False, True):
        chosen = [k for k, task in enumerate(tasks) if task[2] == joint]
        if not chosen:
            continue
        box = np.asarray([
            (tasks[k][0], tasks[k][1], q0, min(q1, off + length) - q0, t0, t1 - t0 + 1)
            for k in chosen for (off, length, *_), (q0, q1, t0, t1) in zip(tasks[k][3], tasks[k][4])
        ], dtype=np.int32)
        offsets, counts, q, t = trace_columns(*(np.ascontiguousarray(c) for c in box.T), joint)
        counts = np.maximum(counts, 0).astype(np.int64)
        ends = np.cumsum(counts)
        starts = ends - counts
        take = np.repeat(np.asarray(offsets[:len(counts)], dtype=np.int64) - starts, counts) + np.arange(int(counts.sum()))
        q, t = q[take].astype(np.int64), t[take].astype(np.int64)
        q_res = np.minimum(q_aa[np.repeat(q_offsets[box[:, 0]], counts) + q], 21)
        t_res = np.minimum(t_aa[np.repeat(t_offsets[box[:, 1]], counts) + t], 21)
        # Between two pairs, the query advances 3, 2 or 4 bases plus 3 per inserted residue.
        dq, dt = np.diff(q, append=0), np.diff(t, append=0)
        ins = np.where(dq % 3 == 1, dq - 4, dq - 2) // 3
        ins[dq % 3 == 0] = dq[dq % 3 == 0] // 3 - 1
        ins[ends[counts > 0] - 1] = 0
        dt[ends[counts > 0] - 1] = 1
        columns = (q, t, *(np.r_[0, np.cumsum(x, dtype=np.int64)] for x in (q_res == t_res, ins, (ins > 0).astype(int) + (dt > 1))))
        boxes, at = list(zip(starts.tolist(), ends.tolist())), 0
        for k in chosen:
            n = len(tasks[k][4])
            totals[k] = _spliced_path_totals(tasks[k][3], boxes[at : at + n], columns)
            at += n
    return totals


def _chain_and_emit_chunk(
    chunk_hits: _compact.Windows | None,
    qdata: dict, q_alpha_joint: np.ndarray, q_alpha_zero: np.ndarray, q_bias: np.ndarray,
    idx: ParallaxIndex, models: ParallaxModels,
    q_gpu: dict | None, use_gpu: bool,
    max_target_seqs: int, max_hsps: int,
    release_multi_block: bool = True, packed: bool = False, span_cache=None, retained=None,
) -> Iterator[list[dict]] | list[list[dict]] | _compact.Chains:
    """Process a single block's columnar results, then expand by query as needed."""
    h = chunk_hits
    n = len(qdata["q_names"])
    # Cluster all surviving windows before target truncation so spliced multi-exon boosts
    # preserve exact -k prefix invariance; final max_target_seqs truncation runs below.
    c = None if h is None else _compact.clusters(h, len(h.si), rvq_cb=models.rvq_cb, qdata=qdata)
    if c is None:
        if packed:
            return _compact.chains(None, None, None, None, (), idx.blocks[0], qdata)
        return [[] for _ in range(n)]
    has_spliced = bool(c.spliced)
    trace, offset = h.trace[c.winners].copy(), h.off[c.winners].copy()
    # With one HSP, drop the targets that cannot be reported before anything is traced.
    keep = contenders = None
    can_truncate = 0 < max_target_seqs < h.block.n_targets
    if max_hsps <= 1:
        if can_truncate and len(c.winners) > 0:
            q_c = h.si[c.winners] >> 1
            r_ord = np.lexsort((c.rank, q_c))
            r_s = c.rank[r_ord]
            new_r = np.r_[True, r_s[1:] != r_s[:-1]]
            first_r = r_ord[new_r]
            keep_r_idx = _compact._within(q_c[first_r], max_target_seqs)
            if len(keep_r_idx) < len(first_r):
                allowed = np.zeros(int(c.rank.max()) + 1, dtype=bool)
                allowed[c.rank[first_r[keep_r_idx]]] = True
                if has_spliced:
                    # Chaining can only improve a target. One without a chain survives the final cut only
                    # if it is inside the limit already, under the same key (E-value, bits, target).
                    chained = np.fromiter(c.spliced, np.int64, len(c.spliced))
                    allowed[c.rank[chained]] = True
                    b_ord = np.lexsort((-h.bits[c.winners], h.ev[c.winners], c.rank))
                    b_ord = b_ord[np.r_[True, c.rank[b_ord[1:]] != c.rank[b_ord[:-1]]]]
                    b_ord = b_ord[np.isin(q_c[b_ord], q_c[chained])]
                    b_win = c.winners[b_ord]
                    b_ord = b_ord[np.lexsort((h.target[b_win], -h.bits[b_win], h.ev[b_win], q_c[b_ord]))]
                    allowed[c.rank[b_ord[_compact._within(q_c[b_ord], max_target_seqs)]]] = True
                m_c = allowed[c.rank]
                if not np.all(m_c):
                    old_to_new = np.full(len(c.winners), -1, dtype=np.int64)
                    old_to_new[m_c] = np.arange(int(m_c.sum()), dtype=np.int64)
                    m_multi = old_to_new[c.multi]
                    m_keep_m = m_multi >= 0
                    new_sp = (
                        {int(old_to_new[ci_s]): sp_v for ci_s, sp_v in c.spliced.items() if old_to_new[ci_s] >= 0}
                        if has_spliced else None
                    )
                    c = _compact.Clusters(
                        c.winners[m_c], c.rank[m_c],
                        m_multi[m_keep_m], c.start[m_keep_m], c.length[m_keep_m], new_sp,
                    )
                    trace, offset = trace[m_c], offset[m_c]
        # A spliced chain changes only the scores of its own target, so every other target already
        # has its winner. Clusters that cannot win are never traced.
        best = _compact.select_hsps(h, c, trace, offset, max_hsps, qdata["q_nt_lens"])
        contenders = np.zeros(len(c.winners), dtype=bool)
        contenders[best] = True
        if c.spliced:
            contenders |= np.isin(c.rank, c.rank[np.fromiter(c.spliced, np.int64, len(c.spliced))])
        else:
            keep = best

    # Collect targets needing O(L_exon) Gotoh traceback (unspliced multi-window clusters +
    # multi-window exon components of spliced chains; NEVER dense Gotoh over introns!)
    spliced_multi_reqs: list[tuple[int, int, int, int, int]] = []  # (c_idx, ex_pos, win_row, ex_off, ex_len)
    if has_spliced:
        for c_idx, ex_specs in c.spliced.items():
            for ex_pos, (w_row, ex_off, ex_len, is_m, *_) in enumerate(ex_specs):
                if is_m:
                    spliced_multi_reqs.append((c_idx, ex_pos, w_row, ex_off, ex_len))

    need_tb_targets = []
    if len(c.multi):
        need_tb_targets.append(h.target[c.winners[c.multi]])
    can_trace_spliced = has_spliced and all(x is not None for x in (qdata.get("q_aa"), q_alpha_joint, q_alpha_zero, q_bias))
    if can_trace_spliced:
        need_tb_targets.append(h.target[c.winners[np.fromiter(c.spliced, np.int64, len(c.spliced))]])
    elif spliced_multi_reqs:
        need_tb_targets.append(h.target[np.array([r[2] for r in spliced_multi_reqs], dtype=np.int64)])

    off_new = None
    span_new = None
    spliced_ex_traces: dict[tuple[int, int], tuple[np.ndarray, int, int]] = {}
    if need_tb_targets:
        blk = h.block
        all_tb_t = np.concatenate(need_tb_targets) if len(need_tb_targets) > 1 else need_tb_targets[0]
        if retained:
            ha, t_gpu = retained['targets']
        else:
            ha, t_gpu = selected_arrays(blk, models.device if use_gpu else None, all_tb_t, models=models)
        use_gpu_blk = use_gpu and (t_gpu is not None) and (q_gpu is not None)
        q_prof = qdata.get("q_3di_prof")

        def _run_exon_tb(cpq, cpt, cpo, cpl, is_j: bool, again: bool = False):
            tb_go, tb_ge, tb_fs = (CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_FS_J) if is_j else (CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS)
            def walk(cpq, cpt, cpo, cpl):
                if use_gpu_blk and _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
                    return fsw3_traceback_batch_cuda(
                        cpq, cpt, cpo, cpl, q_gpu, t_gpu, ha["t_offsets"],
                        models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                        tb_go, tb_ge, tb_fs, CALIBRATED_STOP_PEN, is_j, q_stride=3,
                    )
                qa_use = q_alpha_joint if is_j else q_alpha_zero
                return fsw3_traceback_batch_fast(
                    cpq, cpt, cpo, cpl, qdata["s_offsets"], qdata["q_aa"], qdata["q_3di"], qa_use, q_bias,
                    ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"],
                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                    tb_go, tb_ge, tb_fs, CALIBRATED_STOP_PEN, q_stride=3,
                    q_3di_prof_flat=q_prof,
                    q_tok_p3=(qdata.get("_q_tok_p3") if getattr(idx, "has_tok_store", False) else None),
                    t_tok_p3=(ha if getattr(idx, "has_tok_store", False) else None),
                )
            return _compact.shared_span_trace(span_cache, (is_j, again), (cpq, cpt, cpo, cpl), walk)

        # Whole clusters and multi-window exons share one launch per channel: each launch lasts at
        # least as long as its largest pair, and the later output pass reuses one launch's rows.
        multi = np.arange(len(c.multi)) if contenders is None else np.flatnonzero(contenders[c.multi])
        req = np.asarray(spliced_multi_reqs, dtype=np.int64).reshape(-1, 5)
        rows = np.r_[c.winners[c.multi[multi]], req[:, 2]]
        spans = np.r_[np.c_[c.start[multi], c.length[multi]], req[:, 3:]].astype(np.int32)
        traced_rows = np.zeros((len(rows), 9), dtype=np.int32)
        for is_j in (False, True):
            take = np.flatnonzero(h.joint[rows] == is_j)
            if len(take):
                which = rows[take]
                traced_rows[take] = _run_exon_tb(h.si[which], h.target[which], *(np.ascontiguousarray(x) for x in spans[take].T), is_j)
        positive = traced_rows[:, 4] > 0
        done = np.flatnonzero(positive[: len(multi)])
        if len(done):
            to = c.multi[multi[done]]
            trace[to], offset[to] = traced_rows[done], spans[done, 0]
            off_new, span_new = h.off.copy(), h.span.copy()
            off_new[c.winners[to]], span_new[c.winners[to]] = spans[done].T
        for k in np.flatnonzero(positive[len(multi):]).tolist():
            ci_r, ep_r, _, eo_r, el_r = spliced_multi_reqs[k]
            spliced_ex_traces[(ci_r, ep_r)] = (traced_rows[len(multi) + k], eo_r, el_r)

        def _trace_columns(cpq, cpt, cpo, cpl, cto, ctl, is_j: bool):
            """Aligned residue pairs of each box: (offsets, counts, query positions, target positions)."""
            tb_go, tb_ge, tb_fs = (CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_FS_J) if is_j else (CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS)
            penalties = (tb_go, tb_ge, tb_fs, CALIBRATED_STOP_PEN)
            tables = (models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS)
            q_host = (qdata["s_offsets"], qdata["q_aa"], qdata["q_3di"], q_alpha_joint if is_j else q_alpha_zero, q_bias)
            t_host = (ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"])
            has_tok = getattr(idx, "has_tok_store", False)
            columns = None
            if use_gpu_blk:
                # Without structure weights the query has no token profile either.
                q_dev = q_gpu if is_j else {**q_gpu, "q_alpha": backend(q_gpu["q_alpha"].device).zeros_like(q_gpu["q_alpha"]), "_tok_meta": None}
                columns = fsw3_trace_box_columns_batch_cuda(
                    cpq, cpt, cpo, cpl, cto, ctl, q_dev, {**t_gpu, "_host_tok": ha} if has_tok else t_gpu,
                    *tables, *penalties, q_stride=3, cpu_fallback_args=(*q_host, *t_host, q_prof),
                )
            if columns is None:
                columns = fsw3_trace_box_columns_batch_fast(
                    cpq, cpt, cpo, cpl, cto, ctl, *q_host, *t_host, *tables, *penalties, q_stride=3, q_3di_prof_flat=q_prof,
                    q_tok_p3=(qdata.get("_q_tok_p3") if has_tok else None), t_tok_p3=(ha if has_tok else None),
                )
            if columns is None:
                raise RuntimeError("Spliced alignment needs the native library; run `parallax build-native`.")
            return columns

    h_eff = h if off_new is None else h._replace(off=off_new, span=span_new)
    spliced_exons_map: dict[tuple[int, ...], list[tuple[int, int, int, int, int, int]]] | None = None
    exons_of: dict[int, list[tuple[int, int, int, int, int, int]]] = {}
    if has_spliced:
        ev_new = h_eff.ev.copy()
        bits_new = h_eff.bits.copy()
        if off_new is None:
            off_new = h_eff.off.copy()
            span_new = h_eff.span.copy()
        spliced_exons_map = {}
        dna_flat = qdata.get("q_dna_flat")
        dna_offs = qdata.get("q_dna_offsets")
        q_nt_lens = qdata.get("q_nt_lens")
        traced_hits = []
        for c_idx, ex_specs in c.spliced.items():
            w_win = int(c.winners[c_idx])
            qi_v = int(h.si[w_win]) >> 1
            st_v = int(h.si[w_win]) & 1
            has_dna = (dna_flat is not None and dna_offs is not None and q_nt_lens is not None and qi_v < len(q_nt_lens))
            d_s = int(dna_offs[qi_v]) if has_dna else 0
            d_l = int(q_nt_lens[qi_v]) if has_dna else 0

            # Per-exon records: [q0, q1, t0, t1, alen, nid, nmm, ngo, nfs, ev, bits, ex_off, ex_len, channel, excess]
            ex_recs = []
            for ex_pos, (w_row, ex_off, ex_len, is_m, *excess) in enumerate(ex_specs):
                if (c_idx, ex_pos) in spliced_ex_traces:
                    tb_e, base_e, len_e = spliced_ex_traces[(c_idx, ex_pos)]
                else:
                    tb_e, base_e, len_e = h.trace[w_row], int(h.off[w_row]), int(h.span[w_row])
                if int(tb_e[4]) <= 0:
                    continue
                q0_e = int(base_e) + int(tb_e[0])
                q1_e = int(base_e) + int(tb_e[1]) + 3
                ex_recs.append([
                    q0_e, q1_e, int(tb_e[2]), int(tb_e[3]),
                    int(tb_e[4]), int(tb_e[5]), int(tb_e[6]), int(tb_e[7]), int(tb_e[8]),
                    float(h.ev[w_row]), float(h.bits[w_row]),
                    int(base_e), int(len_e), bool(h.joint[w_row]), float(excess[0]) if excess else 0.0,
                ])
            if len(ex_recs) < 2:
                if len(ex_recs) == 1:
                    r0 = ex_recs[0]
                    offset[c_idx] = r0[0]
                    trace[c_idx] = np.array([0, max(0, r0[1] - r0[0] - 3), r0[2], r0[3], r0[4], r0[5], r0[6], r0[7], r0[8]], dtype=np.int32)
                    ev_new[w_win] = r0[9]
                    bits_new[w_win] = np.float32(r0[10])
                    off_new[w_win] = r0[11]
                    span_new[w_win] = r0[12]
                continue
            ex_recs.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
            # Snapshot untrimmed exon records & original target lengths so BOTH trim_a and trim_b
            # are deducted across ALL exons (i=0, middle, last -> zero anti-conservative double-counting!)
            ex_recs_orig = [list(r) for r in ex_recs]
            orig_lt = [max(1, r[3] - r[2] + 1) for r in ex_recs]

            # Snap each adjacent intron boundary to canonical GT..AG / GC..AG splice junctions & trim overshoot
            ti_v = int(h.target[w_win])
            choices = _compact.gap_choices(
                float(q_nt_lens[qi_v]) if q_nt_lens is not None else float(ex_recs[-1][1]),
                float(h.block.t_offsets[ti_v + 1] - h.block.t_offsets[ti_v]),
            )
            gap_areas = []
            for k in range(len(ex_recs) - 1):
                ea, eb = ex_recs[k], ex_recs[k + 1]
                lt_a_cur = max(1, ea[3] - ea[2] + 1)
                lt_b_cur = max(1, eb[3] - eb[2] + 1)
                nq1_a, nt1_a, nq0_b, nt0_b, sr_k = _compact.snap_splice_junction(
                    ea[1], ea[3], eb[0], eb[2], dna_flat if has_dna else None, d_s, d_l, st_v,
                )
                trim_a = max(0, ea[3] - nt1_a)
                trim_b = max(0, nt0_b - eb[2])
                if trim_a > 0 and nq1_a > ea[0] + 3 and nt1_a >= ea[2]:
                    fa = max(0.0, float(lt_a_cur - trim_a)) / float(lt_a_cur)
                    ea[1], ea[3] = nq1_a, nt1_a
                    ea[4] = max(1, int(round(ea[4] * fa)))
                    ea[5] = min(ea[4], int(round(ea[5] * fa)))
                    ea[6] = min(ea[4] - ea[5], int(round(ea[6] * fa)))
                elif sr_k > 0 and nq1_a != ea[1] and nq1_a > ea[0] + 3 and nt1_a >= ea[2]:
                    ea[1], ea[3] = nq1_a, nt1_a
                if trim_b > 0 and eb[1] > nq0_b + 3 and eb[3] >= nt0_b:
                    fb = max(0.0, float(lt_b_cur - trim_b)) / float(lt_b_cur)
                    eb[0], eb[2] = nq0_b, nt0_b
                    eb[4] = max(1, int(round(eb[4] * fb)))
                    eb[5] = min(eb[4], int(round(eb[5] * fb)))
                    eb[6] = min(eb[4] - eb[5], int(round(eb[6] * fb)))
                elif sr_k > 0 and nq0_b != eb[0] and eb[1] > nq0_b + 3 and eb[3] >= nt0_b:
                    eb[0], eb[2] = nq0_b, nt0_b
                dq_k = max(0, eb[0] - ea[1])
                dt_k = max(0, eb[2] - ea[3] - 1)
                gap_areas.append(choices * float(1 + dq_k) * float(1 + dt_k))

            # Exact post-trim non-overlapping fraction on EVERY exon (deducts BOTH left & right trims!)
            non_ov_fracs: list[float] = []
            for idx_e, r_e in enumerate(ex_recs):
                kept_lt_e = max(0, r_e[3] - r_e[2] + 1)
                if idx_e > 0:
                    ov_rem = max(0, ex_recs[idx_e - 1][3] - r_e[2] + 1)
                    kept_lt_e = max(0, kept_lt_e - ov_rem)
                non_ov_fracs.append(min(1.0, float(kept_lt_e) / float(orig_lt[idx_e])))

            ev_c, bt_c, imp = _compact.erlang_chain_evalue_bits(
                [r[9] for r in ex_recs], [r[10] for r in ex_recs],
                _compact.crowded_areas(gap_areas, [r[14] for r in ex_recs]), non_ov_fracs,
            )
            if imp:
                q0_all = ex_recs[0][0]
                q1_all = ex_recs[-1][1]
                t0_all = min(r[2] for r in ex_recs)
                t1_all = max(r[3] for r in ex_recs)
                sp_list = [(r[11], r[12], r[0], r[1], r[2], r[3]) for r in ex_recs]
                sum_dt_del = sum(max(0, ex_recs[k + 1][2] - ex_recs[k][3] - 1) for k in range(len(ex_recs) - 1))
                sum_dt_go = sum(1 for k in range(len(ex_recs) - 1) if (ex_recs[k + 1][2] - ex_recs[k][3] - 1) > 0)
                sum_alen = sum(r[4] for r in ex_recs) + sum_dt_del
                sum_nid = sum(r[5] for r in ex_recs)
                sum_nmm = sum(r[6] for r in ex_recs)
                sum_ngo = sum(r[7] for r in ex_recs) + sum_dt_go
                sum_nfs = sum(r[8] for r in ex_recs)
                ev_new[w_win] = ev_c
                bits_new[w_win] = np.float32(bt_c)
                # The chain is reported in its winner's channel. An exon found in the other channel can
                # take another path there, so its interval has to be found again (None).
                joint_v = bool(h.joint[w_win])
                traced = [r[:4] if r[13] == joint_v else None for r in ex_recs_orig]
                task = (int(h.si[w_win]), int(h.target[w_win]), joint_v, sp_list, traced)
                traced_hits.append((c_idx, task, (sum_alen, sum_nid, sum_nmm, sum_ngo, q0_all, q1_all, t0_all, t1_all), sum_nfs))
            else:
                best_ex = min(ex_recs_orig, key=lambda r: (r[9], -r[10]))
                offset[c_idx] = best_ex[0]
                trace[c_idx] = np.array([
                    0, max(0, best_ex[1] - best_ex[0] - 3), best_ex[2], best_ex[3],
                    best_ex[4], best_ex[5], best_ex[6], best_ex[7], best_ex[8],
                ], dtype=np.int32)
                ev_new[w_win] = best_ex[9]
                bits_new[w_win] = np.float32(best_ex[10])
                off_new[w_win] = best_ex[11]
                span_new[w_win] = best_ex[12]
        totals = [approx for _, _, approx, _ in traced_hits]
        if can_trace_spliced and traced_hits:
            for joint_v in (False, True):
                lost = [(task, k) for _, task, _, _ in traced_hits if task[2] == joint_v for k, box in enumerate(task[4]) if box is None]
                if not lost:
                    continue
                spans = np.asarray([(task[0], task[1], *task[3][k][:2]) for task, k in lost], dtype=np.int32)
                found = _run_exon_tb(*(np.ascontiguousarray(x) for x in spans.T), joint_v, again=True)
                for (task, k), at, row in zip(lost, spans[:, 2].tolist(), found.tolist()):
                    # An exon without any alignment in this channel keeps an empty interval.
                    task[4][k] = (at + row[0], at + row[1] + 3, row[2], row[3]) if row[4] > 0 else (at, at, 0, -1)
            exact = _trace_spliced_exons(
                [task for _, task, _, _ in traced_hits], _trace_columns,
                qdata["s_offsets"], qdata["q_aa"], ha["t_offsets"], ha["t_aa"],
            )
            for k, (new, old) in enumerate(zip(exact, totals)):
                if new[0]:
                    q_ok = new[4] is not None and new[5] >= new[4] + 3
                    totals[k] = (*new[:4], *(new[4:6] if q_ok else old[4:6]), *new[6:])
        for (c_idx, task, _, n_fs), (alen, n_id, n_mm, n_go, q0_all, q1_all, t0_all, t1_all) in zip(traced_hits, totals):
            offset[c_idx] = q0_all
            trace[c_idx] = np.array([0, max(0, q1_all - q0_all - 3), t0_all, t1_all, alen, n_id, n_mm, n_go, n_fs], dtype=np.int32)
            spliced_exons_map[(h.block.block_id, task[1], task[0], q0_all, q1_all, t0_all, t1_all, alen)] = exons_of[c_idx] = task[3]
        h_eff = h_eff._replace(ev=ev_new, bits=bits_new, off=off_new, span=span_new)
    if need_tb_targets and len(idx.blocks) > 1 and release_multi_block:
        h.block.release_transient()

    if keep is None:
        keep = _compact.select_hsps(h_eff, c, trace, offset, max_hsps, qdata["q_nt_lens"], exons=exons_of)
        # Final -k-prefix-invariant target truncation (after spliced chain E-value/bitscore update!)
        if can_truncate and len(keep) > 0:
            kw = c.winners[keep]
            q_k = h_eff.si[kw] >> 1
            t_k = h_eff.target[kw]
            e_k = h_eff.ev[kw]
            b_k = h_eff.bits[kw]
            ord_k = np.lexsort((t_k, -b_k, e_k, q_k))
            keys_qt = (q_k[ord_k].astype(np.uint64) << np.uint64(32)) | t_k[ord_k].astype(np.uint64)
            _, first_i, inv_i = np.unique(keys_qt, return_index=True, return_inverse=True)
            ord_t = np.argsort(first_i, kind="stable")
            q_first = q_k[ord_k[first_i[ord_t]]]
            keep_t = np.zeros(len(first_i), dtype=bool)
            keep_t[ord_t[_compact._within(q_first, int(max_target_seqs))]] = True
            keep_mask = np.zeros(len(keep), dtype=bool)
            keep_mask[ord_k[keep_t[inv_i]]] = True
            keep = keep[keep_mask]

    if packed:
        return _compact.chains(h_eff, c, trace, offset, keep, h_eff.block, qdata, spliced_exons=(spliced_exons_map or None))
    return _compact.rows(h_eff, c, trace, offset, keep, qdata, spliced_exons=(spliced_exons_map or None))




def _merge_multiblock_topk(
    blk_ids: list[np.ndarray],
    blk_scores: list[np.ndarray],
    top_k: int,
    blk_offsets: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge per-block (W, K_b) top-K candidate tables into exact global top-K (W, K_eff) per row.

    Breaks score ties deterministically by ascending global target index (matching 1-block order).
    """
    if not blk_ids or top_k <= 0:
        return np.empty((0, 0), np.int32), np.empty((0, 0), np.int32)
    offsets = blk_offsets if blk_offsets is not None and len(blk_offsets) == len(blk_ids) else None
    acc = BlockTopK(top_k, offsets=offsets)
    for i, (targets, score) in enumerate(zip(blk_ids, blk_scores)):
        acc.add(i, targets, score)
    return acc.result()


def _window_dense_k_cap(qdata: dict, vw: np.ndarray, k_max: int, models, idx) -> np.ndarray | None:
    """Continuous foldability-proportional dense retrieval budget k_w = rint(k_max * Phi_win(w)) in [0, k_max]."""
    tm = tok_manifold_for_index(models, idx)
    wfc = qdata.get("win_frame_conf")
    if tm is None or not getattr(tm, "is_dual_depth", False) or wfc is None or len(wfc) != len(qdata["win_pooled"]):
        return None
    mu_r = float(tm.mu_conf_rev)
    cc = max(mu_r + 0.05, float(getattr(models, "c_cal", 0.6901)))
    wf_sub = np.asarray(wfc[vw], dtype=np.float64)
    wf_sub = np.where(np.isfinite(wf_sub), wf_sub, 0.0)
    c_peak = np.max(wf_sub, axis=1) if wf_sub.shape[1] > 0 else np.zeros(len(vw), dtype=np.float64)
    phi_w = np.clip((c_peak - mu_r) / (cc - mu_r), 0.0, 1.0)
    return np.rint(float(k_max) * phi_w).astype(np.int32)


def _window_sparse_and_nb_caps(qdata: dict, k_sp_max: int, models, idx) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Continuous foldability-proportional sparse & NB-3Di budgets: SPARSE_TOP_K/0 when Phi_win=0, 3*SPARSE_TOP_K when Phi_win=1."""
    tm = tok_manifold_for_index(models, idx)
    wfc = qdata.get("win_frame_conf")
    wqi = qdata.get("win_q_idx")
    if tm is None or not getattr(tm, "is_dual_depth", False) or wfc is None or (wqi is not None and len(wfc) != len(wqi)):
        return None, None
    mu_r = float(tm.mu_conf_rev)
    cc = max(mu_r + 0.05, float(getattr(models, "c_cal", 0.6901)))
    wf = np.asarray(wfc, dtype=np.float64)
    wf = np.where(np.isfinite(wf), wf, 0.0)
    c_peak = np.max(wf, axis=1) if (wf.ndim == 2 and wf.shape[1] > 0) else np.zeros(len(wf), dtype=np.float64)
    phi_w = np.clip((c_peak - mu_r) / (cc - mu_r), 0.0, 1.0)
    base_k = float(k_sp_max) / 3.0
    sp_cap = np.minimum(k_sp_max, np.rint(base_k * (1.0 + 2.0 * phi_w))).astype(np.int32)
    nb_cap = np.minimum(k_sp_max, np.rint(float(k_sp_max) * phi_w)).astype(np.int32)
    return sp_cap, nb_cap


def _mask_topk_by_window_cap(mat_t: np.ndarray, k_cap_w: np.ndarray | None) -> np.ndarray:
    if k_cap_w is None or mat_t.size == 0:
        return mat_t
    cols = np.arange(mat_t.shape[1], dtype=np.int32)[None, :]
    return np.where(cols < k_cap_w[:, None], mat_t, np.int32(-1))


def _bind_dp_confidence(models, idx, device):
    # A boundary probe can run before any ordinary alignment. Use this
    # index's confidence scale, never the previous search's (or cold start's).
    lut = rvq_conf_scale_lut(getattr(models, "c_cal", None), getattr(idx, "t_conf_packed", False))
    set_rvq_conf_lut(lut, device=device)
    return lut


def _sparse_ext_cap(n_targets: int, max_target_seqs: int = 0) -> int:
    """Adaptive iterative-doubling sparse ceiling driven from max(8*SPARSE_TOP_K, max_target_seqs)."""
    return min(int(n_targets), max(8 * SPARSE_TOP_K, int(max_target_seqs)))


def _apply_multiblock_adaptive_extension(
    g_sp_b: np.ndarray,
    g_sp_t: np.ndarray,
    k_init: int,
    eval_boundary_fn,
    k_init_w: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the exact single-block saturation rule globally across merged multi-block sparse top-K."""
    if g_sp_t.size == 0:
        return g_sp_b, g_sp_t
    W, C = g_sp_t.shape
    if k_init_w is None:
        if C <= k_init:
            return g_sp_b, g_sp_t
        kw = np.full(W, k_init, dtype=np.int32)
    else:
        kw = np.clip(k_init_w, 1, C).astype(np.int32)
    b_col = kw - 1
    sat_w = np.nonzero((kw < C) & (g_sp_t[np.arange(W), b_col] >= 0))[0]
    keep_ext = np.zeros(W, dtype=bool)
    if len(sat_w) > 0:
        need_sat = np.asarray(eval_boundary_fn(sat_w, g_sp_b[sat_w, b_col[sat_w]], g_sp_t[sat_w, b_col[sat_w]]), dtype=bool)
        if need_sat.any():
            keep_ext[sat_w[need_sat]] = True
    eff_cap = np.where(keep_ext, C, kw).astype(np.int32)
    return _mask_topk_by_window_cap(g_sp_b, eff_cap), _mask_topk_by_window_cap(g_sp_t, eff_cap)


def _calc_bx_areas_for_pairs(
    pq_a: np.ndarray,
    pt_a: np.ndarray,
    qd_a: dict,
    ha_a: dict,
    blk_a,
    idx_a: ParallaxIndex,
    k0_v: float,
    h_v: float,
) -> np.ndarray:
    """Compute exact Altschul-Gish pair areas honoring `_nuc_area_override` (blastx, swapped tblastn, or tblastx)."""
    _nao = qd_a.get("_nuc_area_override")
    if _nao is None:
        return compute_pair_areas_batch_numba(pq_a, pt_a, qd_a["q_nt_lens"], ha_a["t_offsets"], float(idx_a.total_aa), idx_a.n_targets, k0_v, h_v, False)
    if _nao[0] == "swapped_tblastn":
        return _nao[1].areas(pt_a, ha_a["t_offsets"], k0_v, h_v)
    t_nt_blk = _nao[4][int(blk_a.block_id)]
    return compute_tblastx_areas(pq_a, pt_a, _nao[3], t_nt_blk, float(_nao[1]), int(_nao[2]), k0_v, h_v, bool(_nao[5]))


def _is_swapped_nuc_override(nao) -> bool:
    return nao is not None and (nao[0] == "swapped_tblastn" or (nao[0] == "tblastx" and bool(nao[5])))


def _block_prefilter(block, models, windows, host_query, top_k, use_aa, use_3di, stride,
                     csr_gpu, q_gpu, t_gpu, *, host, targets=None, store=False,
                     seed_params=None, ban_masks=None, q_3di_prof=None, nb_only=False):
    """Run the same seed test with device or host postings, including on late OOM."""
    def settings(csr):
        return (block.n_targets, top_k, csr['max_df'], MIN_UNGAPPED_SCORE, use_aa, use_3di,
                csr['w_m11'], csr['n_m11_keys'], csr['w_3di'], csr['n_3di_keys'], stride)

    xp = backend(getattr(models, 'device', None))
    if (csr_gpu and q_gpu is not None and t_gpu is not None
            and (not nb_only or (("pages" in csr_gpu or "shard_bytes" in csr_gpu) and q_gpu.get("q_3di_prof") is not None))):
        query = dict(q_gpu, q_alpha=q_gpu.get('q_alpha_pref', q_gpu['q_alpha']))
        for attempt in range(2):
            try:
                return prefilter_unified_cuda(
                    *windows, query, t_gpu, csr_gpu, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                    *settings(csr_gpu), keep_ids_on_device=store, nb_only=nb_only,
                )
            except xp.cuda.OutOfMemoryError:
                pass
            if attempt or not hasattr(models, 'park_runner') or not models.park_runner():
                break
            xp.cuda.empty_cache()
        csr_gpu.clear()
        block._gpu_csr = None
        xp.cuda.empty_cache()
    csr = (block.get_transient_csr() if seed_params is None else
           block.get_transient_csr(seed_params=seed_params, ban_masks=ban_masks))
    ha = targets if targets is not None else block._target_views()
    host_kw = {'q_3di_prof_flat': q_3di_prof, 'nb_only': nb_only, 'ext_maps': csr.get('ext_maps')} if host is prefilter_unified_fast else {}
    ids, scores = host(
        *windows, *host_query, ha['t_offsets'], ha['t_aa'], ha['t_3di'], ha['t_bias'],
        BLOSUM62_NATS, MAT3DI_NATS, AA_TO_M11,
        *(csr[f'{name}_{field}'] for name in ('m6', 'm6s', 'm6a', 'm6b', 'd5', 'd5s')
          for field in ('ind', 't', 'p')), *settings(csr), **host_kw,
    )
    if not store:
        return ids, scores
    return to_device(ids, models.device) if xp.cuda is driver else xp.from_numpy(ids)


def _search_chunk_against_block(
    qdata: dict, q_alpha_joint: np.ndarray, q_alpha_pref: np.ndarray, q_alpha_zero: np.ndarray, q_bias: np.ndarray,
    blk: ParallaxBlock, idx: ParallaxIndex, models: ParallaxModels,
    evalue: float, max_target_seqs: int,
    use_joint_channel: bool, use_dense_prefilter: bool,
    use_layer2_comp: bool, use_layer3_rev: bool,
    q_gpu: dict | None, use_gpu: bool,
    t_accum: dict,
    preselected: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    prev_survivors: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    pass2_joint_only: bool = False,
    skip_keys: np.ndarray | None = None,
    retain_postings: bool = True,
    preselected_tau: np.ndarray | None = None,
    k_cert: int | None = None,
    seed_ev_cert: float = 0.0,
    retained=None,
    readers=None,
) -> list[list[dict]]:
    """Run one encoded query chunk against one mmap DB block; returns per-query list of surviving window hits."""
    Nq = len(qdata["q_names"])
    W = len(qdata["win_q_idx"])
    per_q_hits = None
    if W == 0 or blk.n_targets == 0:
        return per_q_hits

    dev = models.device
    ha, t_gpu = selected_arrays(blk, dev if use_gpu else None, preselected[2] if preselected is not None else None, models=models)
    if retained is not None and t_gpu is not None:
        # A chain extends a window on the query only, never on an unselected
        # subject. Keep the same views until the seed and output walks finish.
        retained['targets'] = ha, t_gpu
    set_mgf_rvq_conf_lut(_bind_dp_confidence(models, idx, dev if use_gpu else None))
    use_gpu_blk = use_gpu and (t_gpu is not None) and (q_gpu is not None)

    t1 = time.perf_counter()
    _fm_raw = getattr(models, "fold_manifold", None)
    fm = _fm_raw if (use_joint_channel and use_dense_prefilter and _fm_raw is not None and _fm_raw.supports_block(blk)) else None
    _is_swp_blk = _is_swapped_nuc_override(qdata.get("_nuc_area_override"))
    _bx_sp_k = 3 * SPARSE_TOP_K
    _bx_dn_k = 2 * _bx_sp_k  # scaled smoothly by sigma_f/3 in [0, 1] (1-frame CDS -> 256, 3-frame -> 768)
    k_cap = min(blk.n_targets, max(_bx_sp_k, max_target_seqs)) if _is_swp_blk else min(int(blk.n_targets), 4 * _bx_sp_k)
    k_init = k_cap if _is_swp_blk else min(blk.n_targets, _bx_sp_k)
    stored_ids = None
    if preselected is not None:
        pair_wid, pair_q, pair_t, pair_off, pair_len = preselected
        if skip_keys is not None and len(skip_keys) > 0 and len(pair_q) > 0:
            pk64 = (pair_q.astype(np.uint64) << np.uint64(32)) | pair_t.astype(np.uint64)
            pos_s = np.searchsorted(skip_keys, pk64)
            in_sk = (pos_s < len(skip_keys)) & (skip_keys[np.minimum(pos_s, len(skip_keys) - 1)] == pk64)
            if np.any(in_sk):
                keep_sk = ~in_sk
                pair_wid = pair_wid[keep_sk]
                pair_q = pair_q[keep_sk]; pair_t = pair_t[keep_sk]; pair_off = pair_off[keep_sk]; pair_len = pair_len[keep_sk]
        t_accum["t_prefilter_s"] += time.perf_counter() - t1
        if len(pair_q) == 0:
            return per_q_hits
    else:
        csr_gpu = blk.get_gpu_csr(dev, models=models, retain=retain_postings) if use_gpu_blk else None

        def _run_prefilter(wq_i, wq_o, wq_l, top_k, store=False):
            return _block_prefilter(
                blk, models, (wq_i, wq_o, wq_l),
                (qdata['s_offsets'], qdata['q_aa'], qdata['q_3di'],
                 q_alpha_pref if use_joint_channel else q_alpha_zero, q_bias),
                top_k, not pass2_joint_only, use_joint_channel, 3,
                csr_gpu, q_gpu, t_gpu, host=prefilter_unified_fast, targets=ha, store=store,
                q_3di_prof=qdata.get('q_3di_prof'),
            )

        windows = (qdata["win_q_idx"], qdata["win_q_off"], qdata["win_q_len"])
        _sp_cap_sb, _nb_cap_sb = (None, None) if _is_swp_blk else _window_sparse_and_nb_caps(qdata, _bx_sp_k, models, idx)
        _k_init_run = min(k_init, max(1, max(SPARSE_TOP_K, int(_sp_cap_sb.max())))) if (_sp_cap_sb is not None and len(_sp_cap_sb) > 0) else k_init
        cand_t_raw, stored_ids, win_tau = _stream.prefilter_with_statistics(
            _run_prefilter, windows, _k_init_run, k_cap, dev if csr_gpu is not None else None,
            compute_tau_pairs_cpu, *windows, qdata["s_offsets"], qdata["q_aa"], False,
        )
        if cand_t_raw.size > 0:
            _kw_sb = (
                np.clip(_sp_cap_sb, 1, cand_t_raw.shape[1]).astype(np.int32)
                if _sp_cap_sb is not None
                else np.full(W, cand_t_raw.shape[1], dtype=np.int32)
            )
            cand_t = _mask_topk_by_window_cap(cand_t_raw, _kw_sb)
        else:
            _kw_sb = np.zeros(W, dtype=np.int32)
            cand_t = cand_t_raw

        valid_m = cand_t >= 0
        w_ids, _ = np.nonzero(valid_m)
        pair_wid = w_ids.astype(np.int32)
        pair_q = qdata["win_q_idx"][w_ids].astype(np.int32)
        pair_t = cand_t[valid_m].astype(np.int32)
        pair_off = qdata["win_q_off"][w_ids].astype(np.int32)
        pair_len = qdata["win_q_len"][w_ids].astype(np.int32)

        # Always-on memory-bounded PQ-60 dense retrieval (max over 3 reading frames per window -> exact <=128 pairs/window!)
        _is_swp_blk = _is_swapped_nuc_override(qdata.get("_nuc_area_override"))
        if use_dense_prefilter and use_joint_channel and blk.n_targets > 0:
            w_has = (np.linalg.norm(qdata["win_pooled"], axis=2) > 1e-6).any(axis=1)
            if w_has.any():
                vw = np.nonzero(w_has)[0]
                if _is_swp_blk:
                    _dw_loc, _dt_loc = blk.dense_topk_windows_per_target(qdata["win_pooled"][vw], SPARSE_TOP_K, device=dev)
                    if len(_dw_loc) > 0:
                        d_wids = vw[_dw_loc]
                        pair_wid = np.concatenate([pair_wid, d_wids.astype(np.int32)])
                        pair_q = np.concatenate([pair_q, qdata["win_q_idx"][d_wids].astype(np.int32)])
                        pair_t = np.concatenate([pair_t, _dt_loc.astype(np.int32)])
                        pair_off = np.concatenate([pair_off, qdata["win_q_off"][d_wids].astype(np.int32)])
                        pair_len = np.concatenate([pair_len, qdata["win_q_len"][d_wids].astype(np.int32)])
                else:
                    # Cap dense retrieval at SPARSE_TOP_K (128) and keep stock PQ cosine retrieval for blastx
                    # (full-protein whitened W_qtr amplifies pooling noise on 150-300 bp fragments; whitened B stays for 3rd-channel corroboration).
                    k_dense = min(blk.n_targets, _bx_dn_k)
                    _kw_cap = _window_dense_k_cap(qdata, vw, _bx_dn_k, models, idx)
                    _kd_run = min(k_dense, int(_kw_cap.max())) if (_kw_cap is not None and len(_kw_cap) > 0) else k_dense
                    if _kd_run > 0:
                        top_idx = _mask_topk_by_window_cap(
                            blk.dense_topk_windows(qdata["win_pooled"][vw], _kd_run, device=dev, fold_manifold=fm),
                            _kw_cap,
                        )
                        _fmm_bx = getattr(models, "fold_manifold_mid", None) if fm is not None else None
                        _mv_bx = blk.get_mid_view(_fmm_bx) if (_fmm_bx is not None and hasattr(blk, "get_mid_view")) else None
                        _wmp_bx = qdata.get("win_mid_pooled")
                        if _mv_bx is not None and _wmp_bx is not None and len(_wmp_bx) == len(qdata["win_pooled"]):
                            _mid_idx = _mask_topk_by_window_cap(
                                _fmm_bx.dense_topk_windows_whitened(_wmp_bx[vw], _mv_bx, _kd_run, device=dev, return_scores=False),
                                _kw_cap,
                            )
                            top_idx = np.concatenate([top_idx, _mid_idx], axis=1)
                    else:
                        top_idx = np.empty((len(vw), 0), dtype=np.int32)
                    k_eff = top_idx.shape[1]
                    if k_eff > 0:
                        d_wids = np.repeat(vw, k_eff)
                        d_t = top_idx.reshape(-1).astype(np.int32)
                        ok_d = d_t >= 0
                        if np.any(ok_d):
                            d_wids = d_wids[ok_d]
                            pair_wid = np.concatenate([pair_wid, d_wids.astype(np.int32)])
                            pair_q = np.concatenate([pair_q, qdata["win_q_idx"][d_wids].astype(np.int32)])
                            pair_t = np.concatenate([pair_t, d_t[ok_d]])
                            pair_off = np.concatenate([pair_off, qdata["win_q_off"][d_wids].astype(np.int32)])
                            pair_len = np.concatenate([pair_len, qdata["win_q_len"][d_wids].astype(np.int32)])

        if use_joint_channel and not _is_swp_blk and qdata.get('q_3di_prof') is not None and len(windows[0]) > 0 and blk.n_targets > 0:
            _knb_run = min(blk.n_targets, int(_nb_cap_sb.max())) if (_nb_cap_sb is not None and len(_nb_cap_sb) > 0) else min(blk.n_targets, _bx_sp_k)
            if _knb_run > 0:
                _nb_ix, _ = _block_prefilter(
                    blk, models, windows,
                    (qdata['s_offsets'], qdata['q_aa'], qdata['q_3di'], q_alpha_pref, q_bias),
                    _knb_run, False, True, 3,
                    csr_gpu, q_gpu, t_gpu, host=prefilter_unified_fast, targets=ha,
                    q_3di_prof=qdata.get('q_3di_prof'), nb_only=True,
                )
                _nb_ix = _mask_topk_by_window_cap(_nb_ix, _nb_cap_sb)
            else:
                _nb_ix = np.empty((len(windows[0]), 0), dtype=np.int32)
            _vm_nbx = _nb_ix >= 0; _wi_nbx, _ = np.nonzero(_vm_nbx)
            if len(_wi_nbx) > 0:
                _wi_i32 = _wi_nbx.astype(np.int32)
                pair_wid = np.concatenate([pair_wid, _wi_i32])
                pair_q = np.concatenate([pair_q, qdata['win_q_idx'][_wi_i32].astype(np.int32)])
                pair_t = np.concatenate([pair_t, _nb_ix[_vm_nbx].astype(np.int32)])
                pair_off = np.concatenate([pair_off, qdata['win_q_off'][_wi_i32].astype(np.int32)])
                pair_len = np.concatenate([pair_len, qdata['win_q_len'][_wi_i32].astype(np.int32)])
        if prev_survivors is not None and len(prev_survivors[0]) > 0:
            ps_q, ps_t, ps_o, ps_l = prev_survivors
            # Map (si, off) -> window id cleanly
            _wmap = {(int(qdata["win_q_idx"][wi]), int(qdata["win_q_off"][wi])): wi for wi in range(W)}
            ps_w = np.array([_wmap.get((int(q_i), int(o_i)), -1) for q_i, o_i in zip(ps_q.tolist(), ps_o.tolist())], dtype=np.int32)
            ok_ps = ps_w >= 0
            if np.any(ok_ps):
                pair_wid = np.concatenate([pair_wid, ps_w[ok_ps]])
                pair_q = np.concatenate([pair_q, ps_q[ok_ps].astype(np.int32)])
                pair_t = np.concatenate([pair_t, ps_t[ok_ps].astype(np.int32)])
                pair_off = np.concatenate([pair_off, ps_o[ok_ps].astype(np.int32)])
                pair_len = np.concatenate([pair_len, ps_l[ok_ps].astype(np.int32)])
        if len(pair_q) > 0:
            ord_d = np.lexsort((pair_off, pair_t, pair_q))
            pair_wid = pair_wid[ord_d]
            pair_q = pair_q[ord_d]; pair_t = pair_t[ord_d]
            pair_off = pair_off[ord_d]; pair_len = pair_len[ord_d]
            keep = np.empty(len(pair_q), dtype=bool); keep[0] = True
            keep[1:] = (pair_q[1:] != pair_q[:-1]) | (pair_t[1:] != pair_t[:-1]) | (pair_off[1:] != pair_off[:-1])
            pair_wid = pair_wid[keep]
            pair_q = pair_q[keep]; pair_t = pair_t[keep]; pair_off = pair_off[keep]; pair_len = pair_len[keep]
            if skip_keys is not None and len(skip_keys) > 0 and len(pair_q) > 0:
                pk64 = (pair_q.astype(np.uint64) << np.uint64(32)) | pair_t.astype(np.uint64)
                pos_s = np.searchsorted(skip_keys, pk64)
                in_sk = (pos_s < len(skip_keys)) & (skip_keys[np.minimum(pos_s, len(skip_keys) - 1)] == pk64)
                if np.any(in_sk):
                    keep_sk = ~in_sk
                    pair_wid = pair_wid[keep_sk]
                    pair_q = pair_q[keep_sk]; pair_t = pair_t[keep_sk]; pair_off = pair_off[keep_sk]; pair_len = pair_len[keep_sk]
        t_accum["t_prefilter_s"] += time.perf_counter() - t1

    if len(pair_q) == 0 and not (preselected is None and k_cap > k_init and W > 0 and np.any(cand_t[:, k_init - 1] >= 0)):
        return per_q_hits

    # DP scoring (+ exact fp32 rescore for saturated pairs)
    t2 = time.perf_counter()
    q_prof = qdata.get("q_3di_prof")
    _use_tok_blk = bool(use_joint_channel and getattr(idx, "has_tok_store", False) and qdata.get("_q_tok_p3") is not None and "t_p3_vq" in ha)
    _q_tok_b = qdata.get("_q_tok_p3") if _use_tok_blk else None
    _t_tok_b = ha if _use_tok_blk else None
    cpu_arrs = {
        "q_offsets": qdata["s_offsets"], "q_aa": qdata["q_aa"], "q_3di": qdata["q_3di"],
        "q_alpha": q_alpha_joint, "q_bias": q_bias, "q_3di_prof": q_prof,
        **ha,
    }
    def _score_pairs(pq, pt, po, pl, rev_t: bool, force_fp32: bool = False):
        if use_gpu_blk:
            return fsw3_dual_score_batch_cuda(
                pq, pt, po, pl, q_gpu, t_gpu, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS, CALIBRATED_STOP_PEN,
                rev_t, use_joint_channel, q_stride=3, cpu_arrays=cpu_arrs,
                go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=CALIBRATED_FS_J,
            )
        return fsw3_dual_score_batch_cpu(
            pq, pt, po, pl, qdata["s_offsets"], qdata["q_aa"], qdata["q_3di"], q_alpha_joint, q_bias,
            ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"],
            models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS, CALIBRATED_STOP_PEN,
            rev_t, use_joint_channel, q_stride=3, q_3di_prof_flat=q_prof,
            go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=CALIBRATED_FS_J,
            force_fp32=force_fp32, q_tok_p3=_q_tok_b, t_tok_p3=_t_tok_b,
        )

    sc_evo, sc_jnt = _score_pairs(pair_q, pair_t, pair_off, pair_len, False)
    t_accum["n_dp_pairs"] += len(pair_q)

    if preselected_tau is not None:
        win_tau = preselected_tau
    elif preselected is not None:
        win_tau = compute_tau_pairs_cpu(
            qdata["win_q_idx"], qdata["win_q_off"], qdata["win_q_len"], qdata["s_offsets"], qdata["q_aa"], False,
        )
    # Self-stopping adaptive extension for windows that filled k_init AND whose k_init-th candidate passed evalue!
    cal_e, _cal_j_base = models.cal_evo, models.cal_joint
    _tm_cal = tok_manifold_for_index(models, idx) if _use_tok_blk else None
    cal_j = (
        EValueCalibrator(_cal_j_base.lam0 * _tm_cal.gapped_lam_scale, _cal_j_base.K0, _cal_j_base.fs_pen, _cal_j_base.h_entropy, _cal_j_base.lam_rev, _cal_j_base.K_rev)
        if _tm_cal is not None else _cal_j_base
    )
    w3_cur = float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX))
    if fm is not None:
        lam_c_x, K_c_x, bonf = fm.corrob_cal(False)
        if _tm_cal is not None:
            lam_c_x = float(lam_c_x) * _tm_cal.gapped_corrob_scale
    else:
        lam_c_x, K_c_x = 0.0, 0.0
        m_eff_cur = float(getattr(models, "m_eff_blastx", 2.0)) if use_joint_channel else 1.0
        bonf = max(1.0, min(2.0, m_eff_cur))
    _t_tau_blk = blk.get_target_tau() if getattr(idx, "has_tok_store", False) else None
    if preselected is None and W > 0 and cand_t_raw.size > 0 and np.any(_kw_sb < k_cap):
        ext_thr = min(evalue, 1e-3)
        def _bx_sat_mask(w_rows, b_tids):
            lq = qdata["win_q_idx"][w_rows].astype(np.int32)
            lo = qdata["win_q_off"][w_rows].astype(np.int32)
            ll = qdata["win_q_len"][w_rows].astype(np.int32)
            l_se, l_sj = _score_pairs(lq, b_tids, lo, ll, False, force_fp32=True)
            l_tau_p = np.maximum(win_tau[w_rows], _t_tau_blk[b_tids]) if _t_tau_blk is not None else win_tau[w_rows]
            l_inv_sq = 1.0 / np.sqrt(np.maximum(1.0, l_tau_p))
            l_ae = _calc_bx_areas_for_pairs(lq, b_tids, qdata, ha, blk, idx, cal_e.K0, cal_e.h_entropy)
            l_ev = clamped_exp_evalue(bonf * cal_e.K0 * l_ae, (cal_e.lam0 * l_inv_sq) * l_se)
            if use_joint_channel:
                l_aj = _calc_bx_areas_for_pairs(lq, b_tids, qdata, ha, blk, idx, cal_j.K0, cal_j.h_entropy)
                l_ev = np.minimum(l_ev, clamped_exp_evalue(bonf * cal_j.K0 * l_aj, (cal_j.lam0 * l_inv_sq) * l_sj))
            return l_ev <= ext_thr

        _bcol_sb = _kw_sb - 1
        sat_w = np.nonzero((_kw_sb < k_cap) & (cand_t_raw[np.arange(W), _bcol_sb] >= 0))[0]
        if len(sat_w) > 0:
            need_ext = sat_w[_bx_sat_mask(sat_w, cand_t_raw[sat_w, _bcol_sb[sat_w]].astype(np.int32))]
            if len(need_ext) > 0:
                if stored_ids is not None:
                    xp = backend(models.device)
                    rows = to_device(need_ext, stored_ids.device, dtype=xp.long)
                    ext_t = to_host(stored_ids.index_select(0, rows))
                else:
                    ext_t, _ = _run_prefilter(
                        qdata["win_q_idx"][need_ext], qdata["win_q_off"][need_ext], qdata["win_q_len"][need_ext], k_cap,
                    )
                _cols_ext = np.arange(ext_t.shape[1], dtype=np.int32)[None, :]
                ext_t_new = np.where(_cols_ext >= _kw_sb[need_ext][:, None], ext_t, np.int32(-1))
                em = ext_t_new >= 0
                ew, _ = np.nonzero(em)
                if len(ew) > 0:
                    w_orig = need_ext[ew]
                    epq = qdata["win_q_idx"][w_orig].astype(np.int32)
                    ept = ext_t_new[em].astype(np.int32)
                    if skip_keys is not None and len(skip_keys) > 0 and len(epq) > 0:
                        epk = (epq.astype(np.uint64) << np.uint64(32)) | ept.astype(np.uint64)
                        eps = np.searchsorted(skip_keys, epk)
                        esk = (eps < len(skip_keys)) & (skip_keys[np.minimum(eps, len(skip_keys) - 1)] == epk)
                        if np.any(esk):
                            w_orig = w_orig[~esk]; epq = epq[~esk]; ept = ept[~esk]
                else:
                    w_orig = np.empty(0, dtype=np.int32); epq = np.empty(0, dtype=np.int32); ept = np.empty(0, dtype=np.int32)
                if len(epq) > 0:
                    epo = qdata["win_q_off"][w_orig].astype(np.int32)
                    epl = qdata["win_q_len"][w_orig].astype(np.int32)
                    ese, esj = _score_pairs(epq, ept, epo, epl, False)
                    t_accum["n_dp_pairs"] += len(epq)
                    pair_wid = np.concatenate([pair_wid, w_orig.astype(np.int32)])
                    pair_q = np.concatenate([pair_q, epq]); pair_t = np.concatenate([pair_t, ept])
                    pair_off = np.concatenate([pair_off, epo]); pair_len = np.concatenate([pair_len, epl])
                    sc_evo = np.concatenate([sc_evo, ese]); sc_jnt = np.concatenate([sc_jnt, esj])
                    # Dedup newly appended pairs
                    ord_d = np.lexsort((pair_off, pair_t, pair_q))
                    pair_wid = pair_wid[ord_d]
                    pair_q = pair_q[ord_d]; pair_t = pair_t[ord_d]
                    pair_off = pair_off[ord_d]; pair_len = pair_len[ord_d]
                    sc_evo = sc_evo[ord_d]; sc_jnt = sc_jnt[ord_d]
                    keep = np.empty(len(pair_q), dtype=bool); keep[0] = True
                    keep[1:] = (pair_q[1:] != pair_q[:-1]) | (pair_t[1:] != pair_t[:-1]) | (pair_off[1:] != pair_off[:-1])
                    pair_wid = pair_wid[keep]
                    pair_q = pair_q[keep]; pair_t = pair_t[keep]; pair_off = pair_off[keep]; pair_len = pair_len[keep]
                    sc_evo = sc_evo[keep]; sc_jnt = sc_jnt[keep]

    del stored_ids
    t_accum["t_align_s"] += time.perf_counter() - t2
    if len(pair_q) == 0:
        return per_q_hits

    # Per-window Bartlett tau_LR + exact branch-and-bound nominal filter
    t3 = time.perf_counter()
    tau_per_pair = np.maximum(win_tau[pair_wid], _t_tau_blk[pair_t]) if _t_tau_blk is not None else win_tau[pair_wid]
    inv_sq_tau = 1.0 / np.sqrt(np.maximum(1.0, tau_per_pair))
    p_areas_e = _calc_bx_areas_for_pairs(pair_q, pair_t, qdata, ha, blk, idx, cal_e.K0, cal_e.h_entropy)
    _LAM_E_UB = 1.0
    _LAM_J_UB = 1.00
    ev_nom_e = clamped_exp_evalue(bonf * cal_e.K0 * p_areas_e, (_LAM_E_UB * cal_e.lam0 * inv_sq_tau) * sc_evo)
    b_fold = np.zeros(len(pair_q), dtype=np.float32) if (use_joint_channel and fm is not None) else None
    p_areas_c = None
    if use_joint_channel:
        p_areas_j = _calc_bx_areas_for_pairs(pair_q, pair_t, qdata, ha, blk, idx, cal_j.K0, cal_j.h_entropy)
        ev_nom_j = clamped_exp_evalue(bonf * cal_j.K0 * p_areas_j, (_LAM_J_UB * cal_j.lam0 * inv_sq_tau) * sc_jnt)
        q_err_fac_pre = None
        if (not use_gpu_blk) and _CPU_DP_IS_INT16:
            lam_max = max(_LAM_E_UB * cal_e.lam0, max(_LAM_J_UB * cal_j.lam0, 3.0 * _LAM_J_UB * lam_c_x))
            q_err_fac_pre = np.exp(np.minimum(50.0, lam_max * (pair_len.astype(np.float64) / 64.0)))
        if fm is not None:
            # Since K_c_x == cal_j.K0 (exact Karlin-Altschul prefactor!), reuse p_areas_j directly when equal (0 extra memory!)
            p_areas_c = p_areas_j if abs(K_c_x - cal_j.K0) <= 1e-12 * max(1.0, abs(cal_j.K0)) else _calc_bx_areas_for_pairs(pair_q, pair_t, qdata, ha, blk, idx, K_c_x, cal_j.h_entropy)
            _fmm_c = getattr(models, "fold_manifold_mid", None) if (hasattr(blk, "get_mid_view") and blk.get_mid_view(getattr(models, "fold_manifold_mid", None)) is not None) else None
            _bmax_bx = fm.dual_b_max(_fmm_c) if hasattr(fm, "dual_b_max") else fm.b_max
            x_nm_c = (_LAM_J_UB * lam_c_x * inv_sq_tau) * sc_jnt
            ev_ceil = clamped_exp_evalue(bonf * K_c_x * p_areas_c, harmonic_upper_bound(x_nm_c, _bmax_bx))
            ev_thr_b = (float(evalue) * q_err_fac_pre) if q_err_fac_pre is not None else float(evalue)
            cand_b = np.nonzero(ev_ceil <= ev_thr_b)[0]
            del ev_ceil
            if len(cand_b) > 0:
                _wfn = qdata.get("win_fold_nt_len")
                _plen_b = np.maximum(pair_len[cand_b], _wfn[pair_wid[cand_b]]).astype(np.int32) if (_wfn is not None and len(_wfn) == W) else pair_len[cand_b]
                if _fmm_c is not None and hasattr(fm, "compute_dual_pair_b_nats_blastx"):
                    b_fold[cand_b] = fm.compute_dual_pair_b_nats_blastx(
                        pair_wid[cand_b], pair_t[cand_b], _plen_b, ha["t_offsets"],
                        qdata.get("win_pooled"), qdata.get("win_frame_conf"), models.c_cal, blk,
                        win_mid_emb_raw=qdata.get("win_mid_pooled"), fm_mid=_fmm_c, device=dev,
                        prewhitened_top_3f=qdata.get("_prewhitened_3f_top"),
                        prewhitened_mid_3f=qdata.get("_prewhitened_3f_mid"),
                    ).astype(np.float32)
                else:
                    _pw_t3 = qdata.get("_prewhitened_3f_top")
                    b_fold[cand_b] = fm.compute_pair_b_nats_blastx(
                        pair_wid[cand_b], pair_t[cand_b], _plen_b, ha["t_offsets"],
                        _pw_t3 if (_pw_t3 is not None and len(_pw_t3) > 0) else qdata.get("win_pooled"),
                        qdata.get("win_frame_conf"), models.c_cal, blk, device=dev,
                        is_prewhitened=(_pw_t3 is not None and len(_pw_t3) > 0),
                    ).astype(np.float32)
            ev_nom_c = clamped_exp_evalue(bonf * K_c_x * p_areas_c, harmonic_upper_bound(x_nm_c, b_fold))
            del x_nm_c
            np.minimum(ev_nom_j, ev_nom_c, out=ev_nom_j)
            del ev_nom_c
        ev_nom = np.minimum(ev_nom_e, ev_nom_j)
    else:
        p_areas_j = p_areas_e
        ev_nom_j = None
        ev_nom = ev_nom_e
        q_err_fac_pre = None

    if (not use_gpu_blk) and _CPU_DP_IS_INT16:
        if q_err_fac_pre is not None:
            q_err_fac = q_err_fac_pre
        else:
            lam_max = _LAM_E_UB * cal_e.lam0
            q_err_fac = np.exp(np.minimum(50.0, lam_max * (pair_len.astype(np.float64) / 64.0)))
        cand_fp32 = np.nonzero(ev_nom <= (float(evalue) * q_err_fac))[0].astype(np.int64)
        if len(cand_fp32) > 0:
            se_f, sj_f = _score_pairs(
                pair_q[cand_fp32], pair_t[cand_fp32], pair_off[cand_fp32], pair_len[cand_fp32],
                False, force_fp32=True,
            )
            sc_evo[cand_fp32] = se_f
            ev_nom_e[cand_fp32] = clamped_exp_evalue(
                bonf * cal_e.K0 * p_areas_e[cand_fp32], (_LAM_E_UB * cal_e.lam0 * inv_sq_tau[cand_fp32]) * se_f,
            )
            if use_joint_channel:
                sc_jnt[cand_fp32] = sj_f
                ev_loc_f = clamped_exp_evalue(
                    bonf * cal_j.K0 * p_areas_j[cand_fp32], (_LAM_J_UB * cal_j.lam0 * inv_sq_tau[cand_fp32]) * sj_f,
                )
                if fm is not None and p_areas_c is not None:
                    _wfn2 = qdata.get("win_fold_nt_len")
                    _plen_f = np.maximum(pair_len[cand_fp32], _wfn2[pair_wid[cand_fp32]]).astype(np.int32) if (_wfn2 is not None and len(_wfn2) == W) else pair_len[cand_fp32]
                    _pw_f3 = qdata.get("_prewhitened_3f_top")
                    b_fold[cand_fp32] = fm.compute_pair_b_nats_blastx(
                        pair_wid[cand_fp32], pair_t[cand_fp32], _plen_f, ha["t_offsets"],
                        _pw_f3 if (_pw_f3 is not None and len(_pw_f3) > 0) else qdata.get("win_pooled"),
                        qdata.get("win_frame_conf"), models.c_cal, blk, device=dev,
                        is_prewhitened=(_pw_f3 is not None and len(_pw_f3) > 0),
                    ).astype(np.float32)
                    ev_c_f = clamped_exp_evalue(
                        bonf * K_c_x * p_areas_c[cand_fp32],
                        harmonic_upper_bound((_LAM_J_UB * lam_c_x * inv_sq_tau[cand_fp32]) * sj_f, b_fold[cand_fp32]),
                    )
                    ev_nom_j[cand_fp32] = np.minimum(ev_loc_f, ev_c_f)
                else:
                    ev_nom_j[cand_fp32] = ev_loc_f
                ev_nom[cand_fp32] = np.minimum(ev_nom_e[cand_fp32], ev_nom_j[cand_fp32])
            else:
                ev_nom[cand_fp32] = ev_nom_e[cand_fp32]

    if use_layer2_comp:
        e_only_m = (ev_nom_e <= evalue) & ((ev_nom_j > evalue) if ev_nom_j is not None else True)
        e_only_i = np.nonzero(e_only_m)[0]
        del e_only_m
        if len(e_only_i) > 0:
            lam_ref_e0 = float(_mgf_root_20x20_exact(np.ascontiguousarray(models.aa_bg, dtype=np.float64), np.ascontiguousarray(models.aa_bg, dtype=np.float64), np.ascontiguousarray(BLOSUM62_NATS, dtype=np.float64)))
            for _t0 in range(0, len(e_only_i), 524_288):
                _sl = e_only_i[_t0:_t0 + 524_288]
                den_e0 = np.maximum(1e-12, np.float64(cal_e.lam0) * inv_sq_tau[_sl] * sc_evo[_sl].astype(np.float64))
                lam_need_e0 = compute_evo_prescreen_lam_need(bonf * cal_e.K0 * p_areas_e[_sl], evalue, den_e0, lam_ref_e0)
                ck_e0 = prescreen_evo_mgf_survivors(
                    pair_q[_sl], pair_t[_sl], pair_off[_sl], pair_len[_sl], lam_need_e0,
                    qdata["s_offsets"], qdata["q_aa"], ha["t_offsets"], ha["t_aa"], ha["t_rvq"],
                    models.rvq_cb, BLOSUM62_NATS, models.aa_bg, False, t_3di_flat=ha["t_3di"],
                    q_gpu=q_gpu if use_gpu_blk else None, t_gpu=t_gpu,
                )
                drop_e0 = _sl[~ck_e0]
                if len(drop_e0) > 0:
                    ev_nom_e[drop_e0] = float(evalue) + 1.0
                    ev_nom[drop_e0] = ev_nom_j[drop_e0] if ev_nom_j is not None else ev_nom_e[drop_e0]
            del e_only_i
    nom_idx = np.nonzero(ev_nom <= evalue)[0].astype(np.int64)
    t_accum["n_nom_survivors"] += len(nom_idx)
    if len(nom_idx) == 0:
        t_accum["t_evalue_s"] += time.perf_counter() - t3
        return per_q_hits

    # Stage A (exact monotone branch-and-bound): Layer-2 compositional adjustment (lambda_final <= lam0)
    # first; pairs with E_L2 > evalue can never survive Layer-3 (delta_rev >= 0).
    s_pq = pair_q[nom_idx]; s_pt = pair_t[nom_idx]; s_po = pair_off[nom_idx]; s_pl = pair_len[nom_idx]
    if use_layer2_comp:
        s_inv = inv_sq_tau[nom_idx]
        # Evolutionary MGF ratio is capped at <= 1.0 and evaluated on exact traced
        # aligned HSP columns BEFORE pass_i & rank_hits; 1.0 is the exact Layer-2 lower bound.
        lam_ya_ratio = np.ones(len(nom_idx), dtype=np.float32)
        ev_l2_e = clamped_exp_evalue(bonf * cal_e.K0 * p_areas_e[nom_idx], np.float64(cal_e.lam0) * s_inv * lam_ya_ratio.astype(np.float64) * sc_evo[nom_idx].astype(np.float64))
        if use_joint_channel:
            # Exact monotone prune #1: drop pairs failing both ev_l2_e and ev_nom_j before joint MGF!
            keep1 = np.nonzero((ev_l2_e <= evalue) | (ev_nom_j[nom_idx] <= evalue))[0]
            if len(keep1) == 0:
                t_accum["t_evalue_s"] += time.perf_counter() - t3
                return per_q_hits
            nom_idx = nom_idx[keep1]; s_pq = s_pq[keep1]; s_pt = s_pt[keep1]; s_po = s_po[keep1]; s_pl = s_pl[keep1]
            lam_ya_ratio = lam_ya_ratio[keep1]; ev_l2_e = ev_l2_e[keep1]; s_inv = s_inv[keep1]
            lam_3d_ratio = np.ones(len(nom_idx), dtype=np.float32)
            j_need = np.nonzero(ev_nom_j[nom_idx] <= evalue)[0]
            if len(j_need) > 0:
                gpu_j = solve_joint_product_mgf_ya_cuda(
                    s_pq[j_need], s_pt[j_need], s_po[j_need], s_pl[j_need],
                    qdata["s_offsets"], ha["t_offsets"], q_gpu, t_gpu,
                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), derive_3di_ka_equilibrium(MAT3DI_NATS)[0], False, w_3di=w3_cur,
                ) if use_gpu_blk else None
                if gpu_j is not None:
                    lam_3d_ratio[j_need] = gpu_j
                else:
                    lam_3d_ratio[j_need] = solve_joint_product_mgf_ya_fast(
                        s_pq[j_need], s_pt[j_need], s_po[j_need], s_pl[j_need],
                        qdata["s_offsets"], qdata["q_aa"], qdata["q_3di"],
                        q_alpha_joint, q_bias, ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_bias"],
                        BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), derive_3di_ka_equilibrium(MAT3DI_NATS)[0], False,
                        q_3di_prof_flat=qdata.get("q_3di_prof"), t_rvq_flat=ha["t_rvq"], rvq_cb=models.rvq_cb, w_3di=w3_cur,
                        target_budget_bytes=_stream.hardware_bytes(t_gpu),
                    )
            ev_l2_j_loc = clamped_exp_evalue(bonf * cal_j.K0 * p_areas_j[nom_idx], np.float64(cal_j.lam0) * s_inv * lam_3d_ratio.astype(np.float64) * sc_jnt[nom_idx].astype(np.float64))
            if fm is not None and p_areas_c is not None:
                x_l2_c = np.float64(lam_c_x) * s_inv * lam_3d_ratio.astype(np.float64) * sc_jnt[nom_idx].astype(np.float64)
                ev_l2_c = clamped_exp_evalue(bonf * K_c_x * p_areas_c[nom_idx], harmonic_upper_bound(x_l2_c, b_fold[nom_idx]))
                ev_l2_j = np.minimum(ev_l2_j_loc, ev_l2_c)
            else:
                ev_l2_j = ev_l2_j_loc
            l2_keep = np.nonzero(np.minimum(ev_l2_e, ev_l2_j) <= evalue)[0]
        else:
            lam_3d_ratio = np.ones(len(nom_idx), dtype=np.float32)
            l2_keep = np.nonzero(ev_l2_e <= evalue)[0]
        if len(l2_keep) == 0:
            t_accum["t_evalue_s"] += time.perf_counter() - t3
            return per_q_hits
        nom_idx = nom_idx[l2_keep]
        s_pq = s_pq[l2_keep]; s_pt = s_pt[l2_keep]; s_po = s_po[l2_keep]; s_pl = s_pl[l2_keep]
        lam_ya_ratio = lam_ya_ratio[l2_keep]; lam_3d_ratio = lam_3d_ratio[l2_keep]
    else:
        lam_ya_ratio = np.ones(len(nom_idx), dtype=np.float32)
        lam_3d_ratio = np.ones(len(nom_idx), dtype=np.float32)

    # Stage B: Uniform Layer-3 reflected-window Q vs rev(T) across BOTH strands of the SAME window
    # keyed by (qi, ti, canon_win_off) so multi-window genes are not over-pooled against 1-window mu_rev!
    if use_layer3_rev:
        rev_evo_s, rev_jnt_s = _compact.reverse_scores(
            s_pq, s_pt, s_po, s_pl, qdata["s_lens"], _score_pairs,
            _CPU_DP_IS_INT16, use_joint_channel,
            qdata['reflections'].at(blk.block_id) if use_gpu_blk and 'reflections' in qdata else None,
        )
    else:
        rev_evo_s = np.zeros(len(nom_idx), dtype=np.float32)
        rev_jnt_s = np.zeros(len(nom_idx), dtype=np.float32)

    # Pass actual window length `pair_len` and per-window `tau_per_pair`!
    ev_arr, bits_arr, chj_arr = score_survivors_batch_numba(
        nom_idx, pair_q, pair_t, pair_len, ha["t_offsets"],
        sc_evo, sc_jnt, rev_evo_s, rev_jnt_s, tau_per_pair,
        lam_ya_ratio, lam_3d_ratio, p_areas_e, p_areas_j,
        cal_e.lam0, cal_e.K0, cal_e.h_entropy, cal_e.lam_rev, cal_e.K_rev,
        cal_j.lam0, cal_j.K0, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev,
        use_joint_channel, False, bonf,
    )
    if use_joint_channel and fm is not None and p_areas_c is not None:
        ev_arr, bits_arr, chj_arr = merge_corroborated_channel(
            ev_arr, bits_arr, chj_arr, nom_idx, pair_len, ha["t_offsets"], pair_t,
            sc_jnt, rev_jnt_s, tau_per_pair, lam_3d_ratio, b_fold[nom_idx], p_areas_c[nom_idx],
            lam_c_x, K_c_x, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev, bonf, False, edge_corrected_area, scratch_bytes=_stream.hardware_bytes(t_gpu),
        )

    traced_evo_x = _compact.EvoPaths(len(pair_q))
    if use_layer2_comp:
        need_h = np.flatnonzero((~chj_arr.astype(bool)) & (ev_arr <= evalue))
        if len(need_h):
            ni_h = nom_idx[need_h]
            if use_gpu_blk and _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback_hsp_counts"):
                tb_h, hsp_c = fsw3_traceback_batch_cuda(
                    pair_q[ni_h], pair_t[ni_h], pair_off[ni_h], pair_len[ni_h],
                    q_gpu, t_gpu, ha["t_offsets"], models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                    CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS, CALIBRATED_STOP_PEN, False, q_stride=3,
                    return_hsp_counts=True,
                )
            else:
                tb_h, hsp_c = fsw3_traceback_batch_fast(
                    pair_q[ni_h], pair_t[ni_h], pair_off[ni_h], pair_len[ni_h],
                    qdata["s_offsets"], qdata["q_aa"], qdata["q_3di"], q_alpha_zero, q_bias,
                    ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"],
                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                    CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS, CALIBRATED_STOP_PEN, q_stride=3,
                    q_3di_prof_flat=q_prof, return_hsp_counts=True,
                    q_tok_p3=_q_tok_b, t_tok_p3=_t_tok_b,
                )
            r_eff = hsp_c
            ev_n, bt_n, cj_n = score_survivors_batch_numba(
                ni_h, pair_q, pair_t, pair_len, ha["t_offsets"],
                sc_evo, sc_jnt, rev_evo_s[need_h], rev_jnt_s[need_h], tau_per_pair,
                r_eff, lam_3d_ratio[need_h], p_areas_e, p_areas_j,
                cal_e.lam0, cal_e.K0, cal_e.h_entropy, cal_e.lam_rev, cal_e.K_rev,
                cal_j.lam0, cal_j.K0, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev,
                use_joint_channel, False, bonf,
            )
            if use_joint_channel and fm is not None and p_areas_c is not None:
                ev_n, bt_n, cj_n = merge_corroborated_channel(
                    ev_n, bt_n, cj_n, ni_h, pair_len, ha["t_offsets"], pair_t,
                    sc_jnt, rev_jnt_s[need_h], tau_per_pair, lam_3d_ratio[need_h], b_fold[ni_h], p_areas_c[ni_h],
                    lam_c_x, K_c_x, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev, bonf, False, edge_corrected_area,
                    scratch_bytes=_stream.hardware_bytes(t_gpu),
                )
            ev_arr[need_h] = ev_n
            bits_arr[need_h] = bt_n
            chj_arr[need_h] = cj_n
            lam_ya_ratio[need_h] = r_eff
            traced_evo_x.insert(ni_h, r_eff, tb_h, cj_n, ev_n, evalue)

    pass_i = np.nonzero(ev_arr <= evalue)[0]
    if len(pass_i) == 0:
        t_accum["t_evalue_s"] += time.perf_counter() - t3
        return per_q_hits

    _nao_rk = qdata.get("_nuc_area_override")
    _swp_rk = _is_swapped_nuc_override(_nao_rk)
    _swp_tile_to_rec = None
    if _swp_rk:
        if isinstance(_nao_rk[-1], dict):
            _umax_t = int(_nao_rk[-2])
            _swp_tile_to_rec = _nao_rk[-1]
        else:
            _umax_t = int(_nao_rk[-1])
        cap_per_q = max(_umax_t * 16, 2048)
        selected = _compact.rank_hits(nom_idx, pass_i, pair_t, ev_arr, bits_arr, cap_per_q, 0)
    else:
        cap_per_q = len(pass_i)
        selected = _compact.rank_hits(nom_idx, pass_i, pair_q, ev_arr, bits_arr, cap_per_q, 1)
    if len(selected) and readers is not None:
        fk = nom_idx[selected]
        selected = selected[readers.requested(blk, pair_q[fk], pair_t[fk], ev_arr[selected], pass2_joint_only)]
    if len(selected):
        fk = nom_idx[selected]
        fpq = pair_q[fk]; fpt = pair_t[fk]; fpo = pair_off[fk]; fpl = pair_len[fk]
        f_chj = chj_arr[selected].astype(bool)
        tb_all = np.zeros((len(fk), 9), dtype=np.int32)
        have_cached_x = np.zeros(len(fk), dtype=bool)
        cached, records = traced_evo_x.read(fk, f_chj)
        tb_all[cached] = records
        have_cached_x[cached] = True
        del cached, records, traced_evo_x
        def trace_targets(wanted=None):
            for is_j in (False, True):
                m = f_chj if is_j else ((~f_chj) & (~have_cached_x))
                if wanted is not None:
                    m = m & wanted
                if not m.any():
                    continue
                tb_go, tb_ge, tb_fs = (CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_FS_J) if is_j else (CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS)
                if use_gpu_blk and _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
                    tb_all[m] = fsw3_traceback_batch_cuda(
                        fpq[m], fpt[m], fpo[m], fpl[m], q_gpu, t_gpu, ha["t_offsets"],
                        models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                        tb_go, tb_ge, tb_fs, CALIBRATED_STOP_PEN, is_j, q_stride=3,
                    )
                else:
                    qa_use = q_alpha_joint if is_j else q_alpha_zero
                    tb_all[m] = fsw3_traceback_batch_fast(
                        fpq[m], fpt[m], fpo[m], fpl[m],
                        qdata["s_offsets"], qdata["q_aa"], qdata["q_3di"], qa_use, q_bias,
                        ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"],
                        models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                        tb_go, tb_ge, tb_fs, CALIBRATED_STOP_PEN, q_stride=3,
                        q_3di_prof_flat=q_prof,
                        q_tok_p3=_q_tok_b, t_tok_p3=_t_tok_b,
                    )

        f_ev_x = ev_arr[selected].copy()
        f_bt_x = bits_arr[selected].copy()
        f_keep_x = np.ones(len(fk), dtype=bool)
        _ly_sel_x = lam_ya_ratio[selected].copy()

        def _recalibrate_traced_rows(row_mask: np.ndarray) -> None:
            if not (use_layer2_comp and use_joint_channel) or not np.any(row_mask):
                return
            jnt_lx = np.flatnonzero(row_mask & f_chj & f_keep_x & (tb_all[:, 4] > 0))
            if not len(jnt_lx):
                return
            _jqo_x = (fpo[jnt_lx] + np.maximum(0, tb_all[jnt_lx, 0])).astype(np.int32)
            _jql_x = np.maximum(3, np.minimum(fpl[jnt_lx] - np.maximum(0, tb_all[jnt_lx, 0]), tb_all[jnt_lx, 1] - tb_all[jnt_lx, 0] + 3)).astype(np.int32)
            # FIX-01: clamp (pair_t_off, pair_t_len) strictly inside [0, Lt] (handles Lt == 0 safely!).
            _tlens_jx = np.maximum(0, ha["t_offsets"][fpt[jnt_lx] + 1] - ha["t_offsets"][fpt[jnt_lx]])
            _jto_x = np.clip(tb_all[jnt_lx, 2].astype(np.int64), 0, _tlens_jx).astype(np.int32)
            _jtl_x = np.clip(tb_all[jnt_lx, 3].astype(np.int64) - tb_all[jnt_lx, 2].astype(np.int64) + 1, 0, _tlens_jx - _jto_x.astype(np.int64)).astype(np.int32)
            _bg3_bx, _, _hw_bx = derive_3di_ka_equilibrium(MAT3DI_NATS)
            _w3_bx = float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX))
            _l3_raw_bx = None
            if use_gpu_blk and q_gpu is not None and t_gpu is not None:
                _l3_raw_bx = solve_joint_product_mgf_ya_cuda(
                    fpq[jnt_lx], fpt[jnt_lx], _jqo_x, _jql_x, qdata["s_offsets"], ha["t_offsets"],
                    q_gpu, t_gpu, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, models.aa_bg, _bg3_bx,
                    is_protein=False, w_3di=_w3_bx, pair_t_off=_jto_x, pair_t_len=_jtl_x,
                )
            if _l3_raw_bx is None:
                _l3_raw_bx = solve_joint_product_mgf_ya_fast(
                    fpq[jnt_lx], fpt[jnt_lx], _jqo_x, _jql_x,
                    qdata["s_offsets"], qdata["q_aa"], qdata["q_3di"], q_alpha_joint, q_bias,
                    ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_bias"],
                    BLOSUM62_NATS, MAT3DI_NATS, models.aa_bg, _bg3_bx,
                    is_protein=False, q_3di_prof_flat=q_prof, t_rvq_flat=ha["t_rvq"], rvq_cb=models.rvq_cb,
                    w_3di=_w3_bx, pair_t_off=_jto_x, pair_t_len=_jtl_x,
                )
            _sel_j = selected[jnt_lx]
            _fk_j = fk[jnt_lx]
            _l_min_x = np.minimum(_jql_x // 3, _jtl_x).astype(np.float64)
            _wt_lx = _l_min_x / (_l_min_x + float(_hw_bx))
            _l3_sh_x = ((1.0 - _wt_lx) * lam_3d_ratio[_sel_j] + _wt_lx * _l3_raw_bx).astype(np.float32)
            _l3_nx = np.minimum(lam_3d_ratio[_sel_j], _l3_sh_x)
            _ev_jx, _bt_jx, _cj_jx = score_survivors_batch_numba(
                _fk_j, pair_q, pair_t, pair_len, ha["t_offsets"],
                sc_evo, sc_jnt, rev_evo_s[_sel_j], rev_jnt_s[_sel_j], tau_per_pair,
                _ly_sel_x[jnt_lx], _l3_nx, p_areas_e, p_areas_j,
                cal_e.lam0, cal_e.K0, cal_e.h_entropy, cal_e.lam_rev, cal_e.K_rev,
                cal_j.lam0, cal_j.K0, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev,
                use_joint_channel, False, bonf,
            )
            if fm is not None and p_areas_c is not None:
                _ev_jx, _bt_jx, _cj_jx = merge_corroborated_channel(
                    _ev_jx, _bt_jx, _cj_jx, _fk_j, pair_len, ha["t_offsets"], pair_t,
                    sc_jnt, rev_jnt_s[_sel_j], tau_per_pair, _l3_nx, b_fold[_fk_j], p_areas_c[_fk_j],
                    lam_c_x, K_c_x, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev, bonf, False, edge_corrected_area,
                    scratch_bytes=_stream.hardware_bytes(t_gpu),
                )
            # FIX-02: Symmetric `jnt_lx -> evo` flip recalibration using v1.3.2's off-diagonal U-statistic Evo MGF!
            _flip_ex = np.flatnonzero((~_cj_jx.astype(bool)) & (_ev_jx <= evalue))
            if len(_flip_ex):
                _rows_fex = jnt_lx[_flip_ex]
                _sel_fex = selected[_rows_fex]
                _fk_fex = fk[_rows_fex]
                if use_gpu_blk and _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback_hsp_counts"):
                    _tb_fex, _reff_fex = fsw3_traceback_batch_cuda(
                        fpq[_rows_fex], fpt[_rows_fex], fpo[_rows_fex], fpl[_rows_fex],
                        q_gpu, t_gpu, ha["t_offsets"], models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                        CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS, CALIBRATED_STOP_PEN, False, q_stride=3,
                        return_hsp_counts=True,
                    )
                else:
                    _tb_fex, _reff_fex = fsw3_traceback_batch_fast(
                        fpq[_rows_fex], fpt[_rows_fex], fpo[_rows_fex], fpl[_rows_fex],
                        qdata["s_offsets"], qdata["q_aa"], qdata["q_3di"], q_alpha_zero, q_bias,
                        ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"],
                        models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                        CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS, CALIBRATED_STOP_PEN, q_stride=3,
                        q_3di_prof_flat=q_prof, return_hsp_counts=True,
                        q_tok_p3=_q_tok_b, t_tok_p3=_t_tok_b,
                    )
                _ly_sel_x[_rows_fex] = _reff_fex
                _ev_fex, _bt_fex, _cj_fex = score_survivors_batch_numba(
                    _fk_fex, pair_q, pair_t, pair_len, ha["t_offsets"],
                    sc_evo, sc_jnt, rev_evo_s[_sel_fex], rev_jnt_s[_sel_fex], tau_per_pair,
                    _reff_fex, _l3_nx[_flip_ex], p_areas_e, p_areas_j,
                    cal_e.lam0, cal_e.K0, cal_e.h_entropy, cal_e.lam_rev, cal_e.K_rev,
                    cal_j.lam0, cal_j.K0, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev,
                    use_joint_channel, False, bonf,
                )
                if fm is not None and p_areas_c is not None:
                    _ev_fex, _bt_fex, _cj_fex = merge_corroborated_channel(
                        _ev_fex, _bt_fex, _cj_fex, _fk_fex, pair_len, ha["t_offsets"], pair_t,
                        sc_jnt, rev_jnt_s[_sel_fex], tau_per_pair, _l3_nx[_flip_ex], b_fold[_fk_fex], p_areas_c[_fk_fex],
                        lam_c_x, K_c_x, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev, bonf, False, edge_corrected_area,
                        scratch_bytes=_stream.hardware_bytes(t_gpu),
                    )
                _ev_jx[_flip_ex] = _ev_fex
                _bt_jx[_flip_ex] = _bt_fex
                _cj_jx[_flip_ex] = _cj_fex
                _still_ex = np.flatnonzero((~_cj_fex.astype(bool)) & (_ev_fex <= evalue))
                if len(_still_ex):
                    _rx = _rows_fex[_still_ex]
                    f_chj[_rx] = False
                    tb_all[_rx] = _tb_fex[_still_ex]
                    f_keep_x[_rx] &= (_tb_fex[_still_ex, 4] > 0)
            f_ev_x[jnt_lx] = _ev_jx
            f_bt_x[jnt_lx] = _bt_jx
            f_keep_x[jnt_lx] &= (_ev_jx <= evalue)

        _k_cert_x = min(int(max_target_seqs), int(k_cert)) if (k_cert is not None and k_cert > 0) else int(max_target_seqs)
        if _swp_rk:
            if _swp_tile_to_rec is not None:
                _rec_of_q = np.array([int(_swp_tile_to_rec.get(nm, i)) for i, nm in enumerate(qdata["q_names"])], dtype=np.int32)
                _subj_key = _rec_of_q[fpq >> 1]
            else:
                _subj_key = fpq >> 1
            front = _compact.target_frontier(fpt, _subj_key, _umax_t, shift=0)
            _q_grp_key = fpt
            _t_grp_key = _subj_key
            _k_grp_lim = _umax_t
        else:
            front = _compact.target_frontier(fpq, fpt, _k_cert_x)
            _q_grp_key = fpq >> 1
            _t_grp_key = fpt
            _k_grp_lim = _k_cert_x

        if front is None:
            trace_targets()
            _recalibrate_traced_rows(np.ones(len(fk), dtype=bool))
        else:
            wanted, first = front
            if seed_ev_cert > 0.0:
                _sd_m = f_ev_x <= seed_ev_cert
                if np.any(_sd_m & (~wanted)):
                    _qt_all0 = (_q_grp_key.astype(np.uint64) << np.uint64(32)) | (_t_grp_key.astype(np.uint64) & np.uint64(0xFFFFFFFF))
                    wanted = wanted | np.isin(_qt_all0, np.unique(_qt_all0[_sd_m]))
            trace_targets(wanted)
            if np.any(tb_all[first, 4] <= 0):
                trace_targets(~wanted)
                _recalibrate_traced_rows(np.ones(len(fk), dtype=bool))
            else:
                _recalibrate_traced_rows(wanted)
                traced_m = wanted.copy()
                from ._host_arrays import trace_rank
                while not np.all(traced_m):
                    wave_m = trace_rank(_q_grp_key, _t_grp_key, f_ev_x, traced_m,
                                        f_keep_x & (tb_all[:, 4] > 0), _k_grp_lim)
                    if not wave_m.any():
                        break
                    trace_targets(wave_m)
                    _recalibrate_traced_rows(wave_m)
                    traced_m |= wave_m
                f_keep_x &= traced_m

        if not np.all(f_keep_x):
            fpq = fpq[f_keep_x]; fpt = fpt[f_keep_x]; fpo = fpo[f_keep_x]; fpl = fpl[f_keep_x]
            f_ev_x = f_ev_x[f_keep_x]; f_bt_x = f_bt_x[f_keep_x]; f_chj = f_chj[f_keep_x]; tb_all = tb_all[f_keep_x]
            _q_grp_key = _q_grp_key[f_keep_x]
        if len(fpq):
            from ._host_arrays import segment_order
            _windows = _compact.Windows(blk, fpq, fpt, fpo, fpl, f_ev_x, f_bt_x, f_chj, tb_all)
            _ord_wx = segment_order(_q_grp_key, hits=_windows, source=np.arange(len(fpq), dtype=np.int64))
            if _ord_wx is None:
                _ord_wx = np.lexsort((-f_bt_x, f_ev_x, _q_grp_key))
            per_q_hits = _compact.Windows(
                blk, fpq[_ord_wx], fpt[_ord_wx], fpo[_ord_wx], fpl[_ord_wx],
                f_ev_x[_ord_wx], f_bt_x[_ord_wx], f_chj[_ord_wx], tb_all[_ord_wx],
            )

    t_accum["t_evalue_s"] += time.perf_counter() - t3
    return per_q_hits


@_stream.query_plan()
def search(
    query_fasta: str | Path,
    target_index: str | Path | ParallaxIndex,
    out_tsv: str | Path | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    models: ParallaxModels | None = None,
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    max_hsps: int = 1,
    genetic_code: int = 1,
    outfmt: str | list[str] | tuple[str, ...] | None = None,
    chunk_nt: int = DEFAULT_STRUCTURAL_CHUNK_NT,
    use_joint_channel: bool = True,
    use_dense_prefilter: bool = True,
    use_layer2_comp: bool = True,
    use_layer3_rev: bool = True,
    keep_nonoverlapping_hsps: bool = False,
    num_iterations: int = 2,
    threads: int | None = None,
    return_hits: bool = True,
    quiet: bool = False,
    return_stats: bool = False,
    _nuc_area_override: tuple | None = None,
    _emit_aln_ops: bool = False,
    _emit_exons: bool = False,
):
    """Streaming, block-sharded PARALLAX blastx search (zero tuning knobs, bounded RAM for 100M+ reads & nr!)."""
    if isinstance(num_iterations, bool) or not isinstance(num_iterations, (int, np.integer)) or int(num_iterations) not in (1, 2):
        raise ValueError(f"num_iterations must be 1 or 2 (got {num_iterations!r})")
    if isinstance(max_hsps, bool) or not isinstance(max_hsps, (int, np.integer)) or int(max_hsps) < 1:
        raise ValueError(f"max_hsps must be a positive integer (got {max_hsps!r})")
    if threads is not None:
        set_native_cpu_threads(int(threads))
    t0 = time.perf_counter()
    own_model = models is None
    if own_model:
        models = ParallaxModels(model_dir=model_dir, device=device, quiet=quiet)
    idx = target_index if isinstance(target_index, ParallaxIndex) else ParallaxIndex(target_index, _device=models.device)
    idx.check_model_compatibility(models)
    if (not quiet and use_joint_channel and idx.n_targets > 0
            and not getattr(idx, "has_tok_store", False)
            and getattr(models, "tok_manifold", None) is not None):
        print(
            "[PARALLAX] Note: target index lacks v1.0.0 dual-scale structural tokens (running legacy 3Di scoring); "
            "rebuild with `parallax makedb` for full v1.0.0 remote-homology sensitivity.",
            file=sys.stderr,
        )
    elif (not quiet and use_joint_channel and idx.n_targets > 0
            and getattr(idx, "has_tok_store", False)
            and getattr(models, "fold_manifold_mid", None) is not None
            and not any(getattr(b, "t_pq_mid", None) is not None for b in idx.blocks)):
        print(
            "[PARALLAX] Note: target index lacks v1.3+ dual-depth L12 embeddings (t_pq_mid.npy); "
            "re-download with `parallax download-db swissprot` or rebuild with `parallax makedb` for full v1.4.0 dual-depth sensitivity.",
            file=sys.stderr,
        )
    from ._execution import execution_index, prepare_inputs
    n_files = len(idx.blocks)
    cols = parse_outfmt(outfmt)
    eff_max_hsps = max(int(max_hsps), 64) if keep_nonoverlapping_hsps else max(1, int(max_hsps))

    xp = backend(models.device)
    use_gpu = str(models.device).startswith("cuda") and xp.cuda.is_available() and (_CUDA_LIB is not None)
    dev = xp.device(models.device if use_gpu else "cpu")

    want_a3m = is_a3m_outfmt(cols)
    want_aln = needs_alignment_cols(cols)
    want_score = needs_score_col(cols)
    want_qcovs = ("qcovs" in cols)
    need_bx_extra = want_aln or want_score
    keep_lines_in_mem = bool(return_hits) or (out_tsv is None)

    a3m_writer = A3MStreamWriter(out_tsv, keep_in_mem=keep_lines_in_mem) if want_a3m else None
    out_fh = None
    close_out = False
    if (not want_a3m) and (out_tsv is not None):
        out_fh, close_out = _open_text_out(out_tsv)
    out_lines: list[str] = []
    n_hits_written = 0
    n_queries_total = 0
    n_windows_total = 0
    t_accum = {"t_encode_s": 0.0, "t_prefilter_s": 0.0, "t_align_s": 0.0, "t_evalue_s": 0.0, "n_dp_pairs": 0, "n_nom_survivors": 0}
    cal_e, cal_j = models.cal_evo, models.cal_joint
    want_pooled = bool(use_dense_prefilter and use_joint_channel)

    def _encode_chunk(recs):
        nonlocal n_queries_total, n_windows_total
        Nq = len(recs)
        n_queries_total += Nq
        te0 = time.perf_counter()
        qdata = _encode_queries(
            recs, models, genetic_code=genetic_code,
            need_3di_prof=bool(use_joint_channel), need_pooled=want_pooled,
            want_tok=bool(getattr(idx, "has_tok_store", False)),
            tok_manifold_override=tok_manifold_for_index(models, idx),
        )
        n_windows_total += len(qdata["win_q_idx"])
        # Constant CALIBRATED_W_3DI_MAX across all residues (Bayesian soft-3Di profile already
        # marginalizes posterior uncertainty; avoids per-residue lambda(alpha_i) drift!)
        _w3 = float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX))
        _cc = max(0.1, float(getattr(models, "c_cal", 0.6826)))
        enc_f32 = qdata["q_encoded_mask"].astype(np.float32) if "q_encoded_mask" in qdata else 1.0
        q_alpha_joint = (
            (enc_f32 * (((_w3 / _cc) * np.sqrt(np.clip(qdata["q_conf"], 0.0, 1.0))).astype(np.float32) if getattr(idx, "t_conf_packed", False) else np.full(len(qdata["q_aa"]), _w3, dtype=np.float32)))
            if use_joint_channel else np.zeros(len(qdata["q_aa"]), dtype=np.float32)
        )
        # Pinsker-scaled confidence weight for the hard-3Di prefilter (DP keeps constant 0.58 with soft-3Di)
        q_alpha_pref = (
            (enc_f32 * (float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX)) * np.sqrt(np.clip(qdata["q_conf"], 0.0, 1.0))).astype(np.float32))
            if use_joint_channel else np.zeros(len(qdata["q_aa"]), dtype=np.float32)
        )
        q_alpha_zero = np.zeros_like(q_alpha_joint)
        q_bias = (
            (enc_f32 * compute_3di_comp_bias_cpu(qdata["s_offsets"], qdata["q_aa"], qdata["q_3di"], MAT3DI_NATS, q_stride=3, q_3di_prof_flat=qdata.get("q_3di_prof")))
            if use_joint_channel else np.zeros(len(qdata["q_aa"]), dtype=np.float32)
        )
        if _nuc_area_override is not None:
            if _nuc_area_override[0] == "swapped_tblastn":
                qdata["_nuc_area_override"] = _nuc_area_override
            else:
                _qmap = _nuc_area_override[3]
                _qarr = np.array([int(_qmap[nm]) for nm, _ in recs], dtype=np.int32)
                qdata["_nuc_area_override"] = ("tblastx", float(_nuc_area_override[1]), int(_nuc_area_override[2]), _qarr, _nuc_area_override[4], bool(_nuc_area_override[5]), int(_nuc_area_override[6]), *_nuc_area_override[7:])
        _tm_s = tok_manifold_for_index(models, idx) if (use_joint_channel and getattr(idx, "has_tok_store", False)) else None
        if _tm_s is not None and qdata.get("_q_z_i8") is not None:
            qdata["_q_tok_p3"] = _tm_s.build_query_buffers(
                qdata["s_offsets"], qdata["q_aa"], qdata["q_conf"], qdata.pop("_q_z_i8"),
                _cc, q_stride=3, q_enc_mask=qdata.get("q_encoded_mask"),
                q_dm_i8_flat=qdata.pop("_q_dm_i8", None), q_dp_i8_flat=qdata.pop("_q_dp_i8", None),
                in_place_z=True,
            )
        else:
            qdata.pop("_q_z_i8", None)
            qdata.pop("_q_dm_i8", None)
            qdata.pop("_q_dp_i8", None)
        t_accum["t_encode_s"] += time.perf_counter() - te0
        return qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias

    def _upload_q(qdata, q_alpha_joint, q_alpha_pref, q_bias):
        if not use_gpu or len(qdata["win_q_idx"]) == 0:
            return None
        xp.cuda.set_device(dev.index if dev.index is not None else xp.cuda.current_device())
        xp.cuda.empty_cache()
        qg = {
            "s_offsets": to_device(qdata["s_offsets"], dev),
            "q_aa": to_device(qdata["q_aa"], dev),
            "q_3di": to_device(qdata["q_3di"], dev),
            "q_alpha": to_device(q_alpha_joint, dev),
            "q_alpha_pref": to_device(q_alpha_pref, dev),
            "q_bias": to_device(q_bias, dev),
        }
        if qdata.get("q_3di_prof") is not None:
            qg["q_3di_prof"] = to_device(qdata["q_3di_prof"], dev)
        _tm_up = tok_manifold_for_index(models, idx)
        if _tm_up is not None and getattr(idx, "has_tok_store", False) and qdata.get("_q_tok_p3") is not None:
            _tm_up.attach_to_q_gpu(qg, qdata["_q_tok_p3"], dev)
        return qg

    from ._iterative import (
        build_blastx_round_profiles,
        default_inclusion_evalue,
        get_block_digests,
    )

    n_iters = int(num_iterations)
    inc_ev_eff = default_inclusion_evalue(idx.total_aa, idx.n_targets)
    # Strict -e / -k invariance: non-swapped blastx retains internal candidates independently of user -k
    # (k_work = max(idx.n_targets, 1)); user -e and -k apply strictly on final emission!
    e_work = max(float(evalue), 10.0, float(inc_ev_eff)) if (n_iters > 1 and use_joint_channel) else float(evalue)
    k_work = int(max_target_seqs) if _is_swapped_nuc_override(_nuc_area_override) else max(int(idx.n_targets), 1)

    def _match_bx_locus(h_item: dict, q_loci: list[dict]) -> int:
        sb_h = int(h_item.get("strand", 0))
        sq0_h = int(h_item.get("s_qstart", 0))
        sq1_h = int(h_item.get("s_qend", sq0_h + 1))
        best_li = -1; best_ov = 0
        for li_m, loc_m in enumerate(q_loci):
            if loc_m["strand"] != sb_h:
                continue
            ov = min(sq1_h, int(loc_m["s_hi"])) - max(sq0_h, int(loc_m["s_lo"]))
            if ov > best_ov:
                best_ov = ov; best_li = li_m
        return best_li

    def _merge_terminal(first, refined, ref, profile):
        if not need_bx_extra:
            from ._host_arrays import merge_translated_hits_fast
            merged = None
            if isinstance(first, _compact.Chains):
                merged = merge_translated_hits_fast(first, first, refined, ref, profile,
                                                    blk_digs[0], n_iters, e_work, k_work, eff_max_hsps)
            elif isinstance(first, _compact.JoinedChains) and isinstance(refined, _compact.JoinedChains):
                tables = _compact.pack_final((first, refined), idx.blocks)
                if tables is not None:
                    a, b = tables
                    merged = merge_translated_hits_fast(a, a, b, ref, profile, a.block.digests(blk_digs),
                                                        n_iters, e_work, k_work, eff_max_hsps)
            if merged is not None:
                return merged
        return _merge_bx_pass2_hits(first, refined, ref, profile['loci_by_ai'], profile['self_digs_by_ai'])

    def _merge_bx_pass2_hits(
        r1_hits_by_q: list[list[dict]],
        round_m: list[list[dict]],
        ref_q: list[int],
        loci_by_ai: list[list[dict]],
        self_digs_by_ai: list[set[tuple[int, int]]],
    ):
        """Merge Pass-2 blastx hits with per-locus isolation, Bonferroni multiplicity charge, and zero unfloored li_n < 0 leaks."""
        n_rd_f = float(n_iters)
        # At most two passes are supported. On the final pass no later
        # refinement needs another materialized copy of all finished hits.
        active = {qi: ai for ai, qi in enumerate(ref_q)}
        for qi_u in range(len(r1_hits_by_q)):
            ai_u = active.get(qi_u)
            if ai_u is None:
                yield r1_hits_by_q[qi_u]
                continue
            q_loci = loci_by_ai[ai_u]
            self_digs = self_digs_by_ai[ai_u]
            cand_hsps: list[dict] = []

            # 1. Pass-1 hits: seeds & exact self-frame keep E1 untouched; non-seeds inside updated loci pay Bonferroni n_rounds * E1;
            #    hits outside updated loci keep E1 untouched!
            for h_1 in r1_hits_by_q[qi_u]:
                if "block_id" not in h_1:
                    continue
                li_1 = _match_bx_locus(h_1, q_loci)
                if li_1 >= 0:
                    bi_1 = blocks_by_id[int(h_1["block_id"])]
                    ti_1 = int(h_1["loc_ti"])
                    d_1 = (int(blk_digs[bi_1][0][ti_1]), int(blk_digs[bi_1][1][ti_1]))
                    if d_1 in q_loci[li_1]["seed_digests"] or d_1 in self_digs:
                        h_c = dict(h_1); h_c["_src_pass"] = 0
                        cand_hsps.append(h_c)
                    else:
                        ev1_adj = min(1e300, float(h_1["evalue"]) * n_rd_f)
                        if ev1_adj <= e_work:
                            h_c = dict(h_1); h_c["evalue"] = ev1_adj; h_c["_src_pass"] = 0
                            cand_hsps.append(h_c)
                else:
                    h_c = dict(h_1); h_c["_src_pass"] = 0
                    cand_hsps.append(h_c)

            # 2. Pass-2 hits: ONLY inside updated loci (li_n >= 0 — closes unfloored active-window loophole!),
            #    excluding seed digests & self-frame digests, charged max(n_rounds * E2, g_floor_locus)!
            for h_n in round_m[ai_u]:
                if "block_id" not in h_n:
                    continue
                li_n = _match_bx_locus(h_n, q_loci)
                if li_n < 0:
                    continue
                loc_n = q_loci[li_n]
                bi_n = blocks_by_id[int(h_n["block_id"])]
                ti_n = int(h_n["loc_ti"])
                d_n = (int(blk_digs[bi_n][0][ti_n]), int(blk_digs[bi_n][1][ti_n]))
                if d_n in loc_n["seed_digests"] or d_n in self_digs:
                    continue
                ev_fl = max(min(1e300, float(h_n["evalue"]) * n_rd_f), float(loc_n["guarantor_floor"]))
                if ev_fl <= e_work:
                    h_c = dict(h_n); h_c["evalue"] = ev_fl; h_c["_src_pass"] = 1
                    cand_hsps.append(h_c)

            by_g: dict[int, list[dict]] = {}
            for h_x in cand_hsps:
                by_g.setdefault(int(h_x["g_ti"]), []).append(h_x)
            dedup_g: list[tuple[tuple[float, float, str], list[dict]]] = []
            for g_id, hl_g in by_g.items():
                hl_g.sort(key=lambda x: (x["evalue"], -x["bitscore"], str(x["sseqid"]), min(int(x["qstart"]), int(x["qend"]))))
                kept_g = []
                kept_ivs: list[tuple[int, int]] = []
                for h_cand in hl_g:
                    lo_c = min(int(h_cand["qstart"]), int(h_cand["qend"]))
                    hi_c = max(int(h_cand["qstart"]), int(h_cand["qend"]))
                    sp_c = max(1, hi_c - lo_c + 1)
                    if any(2 * max(0, min(hi_c, b_iv) - max(lo_c, a_iv) + 1) >= min(sp_c, max(1, b_iv - a_iv + 1)) for a_iv, b_iv in kept_ivs):
                        continue
                    kept_ivs.append((lo_c, hi_c))
                    kept_g.append(h_cand)
                    if len(kept_g) >= eff_max_hsps:
                        break
                if kept_g:
                    best_k = (float(kept_g[0]["evalue"]), -float(kept_g[0]["bitscore"]), str(kept_g[0]["sseqid"]))
                    dedup_g.append((best_k, kept_g))
            dedup_g.sort(key=lambda x: x[0])
            yield [h_x for _, hl_k in dedup_g[:k_work] for h_x in hl_k]

    _e_seed_cap = max(1e-3, float(inc_ev_eff))
    def _run_bx_pass_chunk(qd_p, qa_j_p, qa_p_p, qa_z_p, qb_p, qg_p, prev_by_bi=None, pass2_joint_only: bool = False, skip_by_bi=None, seed_hits_out=None):
        """Run one blastx search pass for a single chunk across 1 or N blocks."""
        if n_iters > 1 and use_joint_channel and use_gpu and not pass2_joint_only:
            qd_p['reflections'] = _compact.ReflectedBlocks()
        Nq_p = len(qd_p["q_names"])
        if len(idx.blocks) == 1:
            blk0 = idx.blocks[0]
            ps0 = None
            if prev_by_bi is not None and prev_by_bi.get(0):
                pl0 = prev_by_bi[0]
                ps0 = (
                    np.array([x[0] for x in pl0], dtype=np.int32),
                    np.array([x[1] for x in pl0], dtype=np.int32),
                    np.array([x[2] for x in pl0], dtype=np.int32),
                    np.array([x[3] for x in pl0], dtype=np.int32),
                )
            bh0 = _search_chunk_against_block(
                qd_p, qa_j_p, qa_p_p, qa_z_p, qb_p,
                blk0, idx, models, e_work, k_work,
                use_joint_channel, use_dense_prefilter, use_layer2_comp, use_layer3_rev,
                qg_p, use_gpu, t_accum, retain_postings=retain_postings, prev_survivors=ps0, pass2_joint_only=pass2_joint_only, readers=readers, skip_keys=(skip_by_bi.get(0) if skip_by_bi is not None else None),
                k_cert=int(max_target_seqs),
                seed_ev_cert=(float(inc_ev_eff) if (n_iters > 1 and not pass2_joint_only) else 0.0),
            )
            need_seed_list = seed_hits_out is not None and e_work > _e_seed_cap
            span_cache = {} if need_seed_list else None
            def chained(windows):
                return _chain_and_emit_chunk(
                    windows, qd_p, qa_j_p, qa_z_p, qb_p, idx, models, qg_p, use_gpu,
                    k_work, eff_max_hsps, release_multi_block=False, packed=True, span_cache=span_cache,
                )
            if need_seed_list:
                seed_hits_out.append(chained(_filter_windows_evalue(bh0, _e_seed_cap)))
            return chained(bh0)

        t_mp0 = time.perf_counter()
        W_ch = len(qd_p["win_q_idx"])
        swapped = _is_swapped_nuc_override(qd_p.get("_nuc_area_override"))
        _bx_sp_g = 3 * SPARSE_TOP_K
        _bx_dn_g = 2 * _bx_sp_g
        k_sp_g = min(idx.n_targets, max(_bx_sp_g, k_work)) if swapped else min(int(idx.n_targets), 4 * _bx_sp_g)
        k_sp_init = k_sp_g if swapped else min(idx.n_targets, _bx_sp_g)
        k_dn_g = min(idx.n_targets, _bx_dn_g)
        w_has = (np.linalg.norm(qd_p["win_pooled"], axis=2) > 1e-6).any(axis=1) if (use_dense_prefilter and use_joint_channel and W_ch > 0) else np.zeros(0, dtype=bool)
        vw = np.nonzero(w_has)[0] if len(w_has) else np.empty(0, dtype=np.int64)
        _sp_g = choose_block_seed_params(idx.total_aa)
        sparse, dense, dense_mid = BlockTopK(k_sp_g), BlockTopK(k_dn_g), BlockTopK(k_dn_g)
        nb_sparse = BlockTopK(k_dn_g)
        _ban_g = _get_ban_masks(idx, dev if use_gpu else None, models)
        for blk, t_gpu_b in _stream.staged_blocks(idx, dev if use_gpu else None, models):
            ugb = use_gpu and (t_gpu_b is not None) and (qg_p is not None)
            csr_g_b = blk.get_gpu_csr(dev, seed_params=_sp_g, ban_masks=_ban_g, store=t_gpu_b, models=models, retain=False) if ugb else None
            if W_ch > 0 and blk.n_targets > 0:
                ct_b, cs_b = _block_prefilter(
                    blk, models, (qd_p['win_q_idx'], qd_p['win_q_off'], qd_p['win_q_len']),
                    (qd_p['s_offsets'], qd_p['q_aa'], qd_p['q_3di'],
                     qa_p_p if use_joint_channel else qa_z_p, qb_p),
                    min(blk.n_targets, k_sp_g), not pass2_joint_only, use_joint_channel, 3,
                    csr_g_b, qg_p, t_gpu_b, host=prefilter_unified_fast,
                    seed_params=_sp_g, ban_masks=_ban_g, q_3di_prof=qd_p.get('q_3di_prof'),
                )
                sparse.add(blk.block_id, ct_b, cs_b)
                del ct_b, cs_b
                if use_joint_channel and not swapped and qd_p.get('q_3di_prof') is not None:
                    _nbi_bx, _nbs_bx = _block_prefilter(
                        blk, models, (qd_p['win_q_idx'], qd_p['win_q_off'], qd_p['win_q_len']),
                        (qd_p['s_offsets'], qd_p['q_aa'], qd_p['q_3di'], qa_p_p, qb_p),
                        min(blk.n_targets, k_dn_g), False, True, 3,
                        csr_g_b, qg_p, t_gpu_b, host=prefilter_unified_fast,
                        seed_params=_sp_g, ban_masks=_ban_g, q_3di_prof=qd_p.get('q_3di_prof'), nb_only=True,
                    )
                    nb_sparse.add(blk.block_id, _nbi_bx, _nbs_bx)
                    del _nbi_bx, _nbs_bx
            if len(vw) > 0 and blk.n_targets > 0 and not swapped:
                di_b, ds_b = blk.dense_topk_windows(qd_p["win_pooled"][vw], min(blk.n_targets, k_dn_g), device=dev, return_scores=True, fold_manifold=getattr(models, "fold_manifold", None))
                dense.add(blk.block_id, di_b, ds_b)
                del di_b, ds_b
                _fmm_g = getattr(models, "fold_manifold_mid", None)
                _mv_g = blk.get_mid_view(_fmm_g) if (_fmm_g is not None and hasattr(blk, "get_mid_view")) else None
                _wmp_g = qd_p.get("win_mid_pooled")
                if _mv_g is not None and _wmp_g is not None and len(_wmp_g) == len(qd_p["win_pooled"]):
                    mi_b, ms_b = _fmm_g.dense_topk_windows_whitened(_wmp_g[vw], _mv_g, min(blk.n_targets, k_dn_g), device=dev, return_scores=True)
                    dense_mid.add(blk.block_id, mi_b, ms_b)
                    del mi_b, ms_b
            blk._clear_buffers()
            del t_gpu_b, csr_g_b
        g_sp_b, g_sp_t = sparse.result()
        g_dn_b, g_dn_t = dense.result()
        g_dnm_b, g_dnm_t = dense_mid.result()
        if len(vw) > 0 and not swapped:
            _kw_g = _window_dense_k_cap(qd_p, vw, _bx_dn_g, models, idx)
            g_dn_t = _mask_topk_by_window_cap(g_dn_t, _kw_g)
            g_dnm_t = _mask_topk_by_window_cap(g_dnm_t, _kw_g)
        g_nb_b, g_nb_t = nb_sparse.result()
        _sp_cap_g, _nb_cap_g = (None, None) if swapped else _window_sparse_and_nb_caps(qd_p, _bx_sp_g, models, idx)
        if _nb_cap_g is not None and g_nb_t.size > 0:
            g_nb_t = _mask_topk_by_window_cap(g_nb_t, _nb_cap_g)
        _win_tau_g = compute_tau_pairs_cpu(qd_p["win_q_idx"], qd_p["win_q_off"], qd_p["win_q_len"], qd_p["s_offsets"], qd_p["q_aa"], False)
        if g_sp_t.size > 0 and (g_sp_t.shape[1] > k_sp_init or _sp_cap_g is not None):
            _fm_r = getattr(models, "fold_manifold", None)
            _has_fm_g = bool(use_joint_channel and use_dense_prefilter and _fm_r is not None and all(_fm_r.supports_block(_b0) for _b0 in idx.blocks))
            _bonf_g = _fm_r.corrob_cal(False)[2] if _has_fm_g else max(1.0, min(2.0, float(getattr(models, "m_eff_blastx", 2.0)) if use_joint_channel else 1.0))
            _ext_thr_g = min(e_work, 1e-3)
            def _eval_sat_bx(sat_w, sat_b, sat_t):
                _bind_dp_confidence(models, idx, dev if use_gpu else None)
                out_n = np.zeros(len(sat_w), dtype=bool)
                for _bi in np.unique(sat_b):
                    _bi_i = int(_bi)
                    if _bi_i < 0: continue
                    _sel = np.nonzero(sat_b == _bi_i)[0]
                    _w_s = sat_w[_sel]; _t_s = sat_t[_sel].astype(np.int32)
                    _q_s = qd_p["win_q_idx"][_w_s].astype(np.int32)
                    _o_s = qd_p["win_q_off"][_w_s].astype(np.int32)
                    _l_s = qd_p["win_q_len"][_w_s].astype(np.int32)
                    _blk_s = idx.blocks[_bi_i]
                    _ha_s, _tg_s = selected_arrays(_blk_s, dev if use_gpu else None, _t_s, models=models)
                    if use_gpu and (_tg_s is not None) and (qg_p is not None):
                        _se_s, _sj_s = fsw3_dual_score_batch_cuda(
                            _q_s, _t_s, _o_s, _l_s, qg_p, _tg_s, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                            CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS, CALIBRATED_STOP_PEN, False, use_joint_channel,
                            go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=CALIBRATED_FS_J,
                        )
                    else:
                        _se_s, _sj_s = fsw3_dual_score_batch_cpu(
                            _q_s, _t_s, _o_s, _l_s, qd_p["s_offsets"], qd_p["q_aa"], qd_p["q_3di"],
                            qa_j_p if use_joint_channel else qa_z_p, qb_p,
                            _ha_s["t_offsets"], _ha_s["t_aa"], _ha_s["t_3di"], _ha_s["t_rvq"], _ha_s["t_bias"],
                            models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                            CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS, CALIBRATED_STOP_PEN, False, use_joint_channel,
                            q_3di_prof_flat=qd_p["q_3di_prof"],
                            go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=CALIBRATED_FS_J, force_fp32=True,
                            q_tok_p3=(qd_p.get("_q_tok_p3") if getattr(idx, "has_tok_store", False) else None),
                            t_tok_p3=(_ha_s if getattr(idx, "has_tok_store", False) else None),
                        )
                    _tau_s = np.maximum(_win_tau_g[_w_s], _blk_s.get_target_tau()[_t_s]) if getattr(idx, "has_tok_store", False) else _win_tau_g[_w_s]
                    _inv_s = 1.0 / np.sqrt(np.maximum(1.0, _tau_s))
                    _ae_s = _calc_bx_areas_for_pairs(_q_s, _t_s, qd_p, _ha_s, _blk_s, idx, cal_e.K0, cal_e.h_entropy)
                    _ev_s = clamped_exp_evalue(_bonf_g * cal_e.K0 * _ae_s, (cal_e.lam0 * _inv_s) * _se_s)
                    if use_joint_channel:
                        _aj_s = _calc_bx_areas_for_pairs(_q_s, _t_s, qd_p, _ha_s, _blk_s, idx, cal_j.K0, cal_j.h_entropy)
                        _tm_sat_bx = tok_manifold_for_index(models, idx)
                        _lj_s = cal_j.lam0 * (_tm_sat_bx.gapped_lam_scale if (getattr(idx, 'has_tok_store', False) and _tm_sat_bx is not None) else 1.0)
                        _ev_s = np.minimum(_ev_s, clamped_exp_evalue(_bonf_g * cal_j.K0 * _aj_s, (_lj_s * _inv_s) * _sj_s))
                    out_n[_sel] = _ev_s <= _ext_thr_g
                    _blk_s._clear_buffers()
                return out_n
            g_sp_b, g_sp_t = _apply_multiblock_adaptive_extension(g_sp_b, g_sp_t, k_sp_init, _eval_sat_bx, k_init_w=_sp_cap_g)
        t_accum["t_prefilter_s"] += time.perf_counter() - t_mp0
        _wmap_p = {(int(qd_p["win_q_idx"][wi]), int(qd_p["win_q_off"][wi])): wi for wi in range(W_ch)} if prev_by_bi is not None else None
        merged_p = _compact.JoinedChains(Nq_p, k_work)
        if seed_hits_out is not None and e_work > _e_seed_cap:
            seed_hits_out.append(_compact.JoinedChains(Nq_p, k_work))
        for bi, blk in enumerate(idx.blocks):
            pw_l, pt_l = [], []
            if g_sp_b.size > 0:
                m_sp = (g_sp_b == bi) & (g_sp_t >= 0)
                if m_sp.any():
                    wi_s, _ = np.nonzero(m_sp)
                    pw_l.append(wi_s.astype(np.int32)); pt_l.append(g_sp_t[m_sp].astype(np.int32))
            # Swapped dense candidates rank windows per target, not targets
            # per window. Consume them immediately; they need no global merge.
            if swapped and len(vw):
                _sw_w, _sw_t = blk.dense_topk_windows_per_target(qd_p["win_pooled"][vw], SPARSE_TOP_K, device=dev)
                if len(_sw_w) > 0:
                    pw_l.append(vw[_sw_w].astype(np.int32)); pt_l.append(_sw_t)
            else:
                if g_dn_b.size > 0:
                    m_dn = (g_dn_b == bi) & (g_dn_t >= 0)
                    if m_dn.any():
                        wi_d, _ = np.nonzero(m_dn)
                        pw_l.append(vw[wi_d].astype(np.int32)); pt_l.append(g_dn_t[m_dn].astype(np.int32))
                if g_dnm_b.size > 0:
                    m_dnm = (g_dnm_b == bi) & (g_dnm_t >= 0)
                    if m_dnm.any():
                        wi_dm, _ = np.nonzero(m_dnm)
                        pw_l.append(vw[wi_dm].astype(np.int32)); pt_l.append(g_dnm_t[m_dnm].astype(np.int32))
            if g_nb_b.size > 0:
                m_nb = (g_nb_b == bi) & (g_nb_t >= 0)
                if m_nb.any():
                    wi_nb, _ = np.nonzero(m_nb)
                    pw_l.append(wi_nb.astype(np.int32)); pt_l.append(g_nb_t[m_nb].astype(np.int32))
            if prev_by_bi is not None and prev_by_bi.get(bi):
                pl_b = prev_by_bi[bi]
                pw_ps = np.array([_wmap_p.get((x[0], x[2]), -1) for x in pl_b], dtype=np.int32)
                pt_ps = np.array([x[1] for x in pl_b], dtype=np.int32)
                ok_ps = pw_ps >= 0
                if np.any(ok_ps):
                    pw_l.append(pw_ps[ok_ps]); pt_l.append(pt_ps[ok_ps])
            if not pw_l:
                continue
            pw = np.concatenate(pw_l); pt = np.concatenate(pt_l)
            pq = qd_p["win_q_idx"][pw].astype(np.int32)
            po = qd_p["win_q_off"][pw].astype(np.int32)
            pl = qd_p["win_q_len"][pw].astype(np.int32)
            keep = _stream.unique_rows((pq, pt, po), dev if use_gpu else None)
            retained = {}
            bh = _search_chunk_against_block(
                qd_p, qa_j_p, qa_p_p, qa_z_p, qb_p,
                blk, idx, models, e_work, k_work,
                use_joint_channel, use_dense_prefilter, use_layer2_comp, use_layer3_rev,
                qg_p, use_gpu, t_accum,
                preselected=(pw[keep], pq[keep], pt[keep], po[keep], pl[keep]), preselected_tau=_win_tau_g, retained=retained,
                pass2_joint_only=pass2_joint_only, readers=readers,
                skip_keys=(skip_by_bi.get(bi) if skip_by_bi is not None else None),
                k_cert=int(max_target_seqs),
                seed_ev_cert=(float(inc_ev_eff) if (n_iters > 1 and not pass2_joint_only) else 0.0),
            )
            need_seeds = seed_hits_out is not None and e_work > _e_seed_cap
            shared = {} if need_seeds else None
            if need_seeds:
                bh_s = _filter_windows_evalue(bh, _e_seed_cap)
                ch_bs = _chain_and_emit_chunk(
                    bh_s, qd_p, qa_j_p, qa_z_p, qb_p,
                    idx, models, qg_p, use_gpu, k_work, eff_max_hsps,
                    release_multi_block=False, packed=True, span_cache=shared, retained=retained,
                )
                seed_hits_out[0].add(ch_bs)
            ch_b = _chain_and_emit_chunk(
                bh, qd_p, qa_j_p, qa_z_p, qb_p,
                idx, models, qg_p, use_gpu, k_work, eff_max_hsps,
                release_multi_block=False, packed=True, span_cache=shared, retained=retained,
            )
            merged_p.add(ch_b)
            del retained, shared
            blk.release_transient()
        return merged_p

    _last_p2_ctx: list = [None]
    def _refine_bx_chunk(r1_hits: list[list[dict]], qdata_0: dict, qa_j_0: np.ndarray, qb_0: np.ndarray, q_gpu_0: dict | None = None, r1_seed_hits: list[list[dict]] | None = None, release_runner_after: bool = False):
        _last_p2_ctx[0] = None
        """Run Pass 2..n_iters aligned-footprint 3Di profile refinement on a single blastx chunk."""
        if n_iters <= 1 or not use_joint_channel or qdata_0.get("q_3di_prof") is None:
            return r1_hits
        Nq_c = len(qdata_0["q_names"])
        # Immutable packed tables and hit lists are never modified in place by the merger.
        r1_hits_by_q = r1_hits
        merged_hits = r1_hits
        q3_cur = qdata_0["q_3di"].copy()
        qp_cur = qdata_0["q_3di_prof"].copy()
        qb_cur = qb_0.copy()
        qa_j_cur = qa_j_0.copy()
        q_gpu_cur = q_gpu_0
        _qt0_c = qdata_0.get("_q_tok_p3")
        q_tok_cur_c = (
            {**_qt0_c, "q_z_i8": _qt0_c["q_z_i8"].copy(), "q_phi_u8": _qt0_c["q_phi_u8"].copy(), "q_tok_bias_u8": _qt0_c["q_tok_bias_u8"].copy(), **({"q_dm_i8": _qt0_c["q_dm_i8"].copy(), "q_dp_i8": _qt0_c["q_dp_i8"].copy()} if ("q_dm_i8" in _qt0_c and "q_dp_i8" in _qt0_c) else {}), **({"q_dm_raw_i8": _qt0_c["q_dm_raw_i8"].copy(), "q_dp_raw_i8": _qt0_c["q_dp_raw_i8"].copy()} if ("q_dm_raw_i8" in _qt0_c and "q_dp_raw_i8" in _qt0_c) else {})}
            if (_qt0_c is not None and n_iters > 2) else _qt0_c
        )
        seed_guar_by_q_locus: list[list[tuple]] = [[] for _ in range(Nq_c)]
        prev_sigs = [b"" for _ in range(Nq_c)]
        act_cand = list(range(Nq_c))
        _w3 = float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX))
        _cc = max(0.1, float(getattr(models, "c_cal", 0.6826)))

        for _it in range(2, n_iters + 1):
            _seed_src = (r1_seed_hits if (_it == 2 and r1_seed_hits is not None and len(r1_seed_hits) == Nq_c) else merged_hits)
            pr = build_blastx_round_profiles(
                act_cand, _seed_src, k_work, prev_sigs, qdata_0, qa_j_cur,
                q3_cur, qp_cur, qb_cur, idx, models, inc_ev_eff, n_iters, seed_guar_by_q_locus,
                q_gpu=q_gpu_cur, use_gpu=use_gpu, use_dense_prefilter=use_dense_prefilter,
                allow_lazy_runner=True, q_tok_cur=q_tok_cur_c,
            )
            if own_model and release_runner_after and _it == n_iters and models.runner is not None:
                models.runner = None
                if use_gpu:
                    xp.cuda.empty_cache()
            if pr is None:
                break
            ref_q = pr["refined_q"]
            qd_a = pr["qdata_act"]
            enc_a = qd_a["q_encoded_mask"].astype(np.float32)
            qa_j_a = enc_a * (((_w3 / _cc) * np.sqrt(np.clip(qd_a["q_conf"], 0.0, 1.0))).astype(np.float32) if getattr(idx, "t_conf_packed", False) else np.full(len(qd_a["q_aa"]), _w3, dtype=np.float32))
            qa_p_a = enc_a * (_w3 * np.sqrt(np.clip(qd_a["q_conf"], 0.0, 1.0))).astype(np.float32)
            qa_z_a = np.zeros_like(qa_j_a)
            qb_a = enc_a * compute_3di_comp_bias_cpu(qd_a["s_offsets"], qd_a["q_aa"], qd_a["q_3di"], MAT3DI_NATS, q_stride=3, q_3di_prof_flat=qd_a.get("q_3di_prof"))

            for ai_u, qi_u in enumerate(ref_q):
                for sb in (0, 1):
                    os0, os1 = int(qdata_0["s_offsets"][(qi_u << 1) | sb]), int(qdata_0["s_offsets"][((qi_u << 1) | sb) + 1])
                    as0, as1 = int(qd_a["s_offsets"][(ai_u << 1) | sb]), int(qd_a["s_offsets"][((ai_u << 1) | sb) + 1])
                    q3_cur[os0:os1] = qd_a["q_3di"][as0:as1]
                    qp_cur[os0:os1] = qd_a["q_3di_prof"][as0:as1]
                    qb_cur[os0:os1] = qb_a[as0:as1]
                    qa_j_cur[os0:os1] = qa_j_a[as0:as1]
            if _it < n_iters and q_tok_cur_c is not None and qd_a.get("_q_tok_p3") is not None:
                qta = qd_a["_q_tok_p3"]
                for ai_u, qi_u in enumerate(ref_q):
                    for sb in (0, 1):
                        os0, os1 = int(qdata_0["s_offsets"][(qi_u << 1) | sb]), int(qdata_0["s_offsets"][((qi_u << 1) | sb) + 1])
                        as0, as1 = int(qd_a["s_offsets"][(ai_u << 1) | sb]), int(qd_a["s_offsets"][((ai_u << 1) | sb) + 1])
                        q_tok_cur_c["q_z_i8"][os0:os1] = qta["q_z_i8"][as0:as1]
                        q_tok_cur_c["q_phi_u8"][os0:os1] = qta["q_phi_u8"][as0:as1]
                        q_tok_cur_c["q_tok_bias_u8"][os0:os1] = qta["q_tok_bias_u8"][as0:as1]
                        if "q_dm_i8" in q_tok_cur_c and "q_dm_i8" in qta:
                            q_tok_cur_c["q_dm_i8"][os0:os1] = qta["q_dm_i8"][as0:as1]
                            q_tok_cur_c["q_dp_i8"][os0:os1] = qta["q_dp_i8"][as0:as1]
                        if "q_dm_raw_i8" in q_tok_cur_c and "q_dm_raw_i8" in qta:
                            q_tok_cur_c["q_dm_raw_i8"][os0:os1] = qta["q_dm_raw_i8"][as0:as1]
                            q_tok_cur_c["q_dp_raw_i8"][os0:os1] = qta["q_dp_raw_i8"][as0:as1]
            if _it < n_iters and use_gpu and q_gpu_cur is not None:
                q_gpu_cur = {
                    **q_gpu_cur,
                    "q_3di": to_device(q3_cur, dev),
                    "q_3di_prof": to_device(qp_cur, dev),
                    "q_alpha": to_device(qa_j_cur, dev),
                    "q_bias": to_device(qb_cur, dev),
                }
                _tm_att_c = tok_manifold_for_index(models, idx)
                if _tm_att_c is not None and getattr(idx, "has_tok_store", False) and q_tok_cur_c is not None:
                    _tm_att_c.attach_to_q_gpu(q_gpu_cur, q_tok_cur_c, dev)

            if 'reflections' in qdata_0:
                reflected = qdata_0['reflections']
                reflected.refine(ref_q, qdata_0, qa_j_0, qb_0, qd_a, qa_j_a, qb_a)
                qd_a['reflections'] = reflected
            if _it == n_iters:
                if not need_bx_extra:
                    qdata_0.clear()
                if q_gpu_0 is not None:
                    q_gpu_0.clear()
                if isinstance(qd_a.get("_q_tok_p3"), dict):
                    qd_a["_q_tok_p3"].pop("q_dm_raw_i8", None)
                    qd_a["_q_tok_p3"].pop("q_dp_raw_i8", None)
            qg_a = _upload_q(qd_a, qa_j_a, qa_p_a, qb_a)
            round_m = _run_bx_pass_chunk(qd_a, qa_j_a, qa_p_a, qa_z_a, qb_a, qg_a, prev_by_bi=pr["prev_surv_by_bi"], pass2_joint_only=True, skip_by_bi=pr.get("skip_keys_by_bi"))
            del qg_a
            if need_bx_extra:
                _last_p2_ctx[0] = (qd_a, qa_j_a, qa_z_a, qb_a)
            merged_hits = _merge_terminal(r1_hits_by_q, round_m, ref_q, pr)
            act_cand = ref_q
        return merged_hits

    def _emit_chunk(chained_all, p1_ctx=None, p2_ctx=None, raw_dna_seqs: list[str] | None = None):
        nonlocal n_hits_written
        if (not need_bx_extra) and (not want_a3m) and (not want_qcovs):
            if isinstance(chained_all, _compact.JoinedChains) and not keep_lines_in_mem and cols == DEFAULT_OUTFMT_COLS:
                packed = _compact.pack_final((chained_all,), idx.blocks)
                if packed is not None:
                    chained_all = packed[0]
            if (isinstance(chained_all, _compact.Chains) and not keep_lines_in_mem
                    and cols == DEFAULT_OUTFMT_COLS):
                written = chained_all.write_default(out_tsv, out_fh, float(evalue), max_targets=(int(max_target_seqs) if int(max_target_seqs) < k_work else None))
                if written is not None:
                    n_hits_written += written
                    return

        filtered_per_q: list[tuple[int, list[dict]]] = []
        for qi_c, qh in enumerate(chained_all):
            if not qh:
                continue
            if float(evalue) < e_work:
                qh = [h for h in qh if float(h["evalue"]) <= float(evalue)]
                if not qh:
                    continue
            if int(max_target_seqs) < k_work:
                by_t: dict[int, list[dict]] = {}
                for h in qh:
                    by_t.setdefault(int(h["g_ti"]), []).append(h)
                if len(by_t) > int(max_target_seqs):
                    top_ts = sorted(by_t.items(), key=lambda kv: min((x["evalue"], -x["bitscore"], str(x["sseqid"])) for x in kv[1]))[:int(max_target_seqs)]
                    qh = [h for _, hl in top_ts for h in hl]
            qh.sort(key=lambda x: (x["evalue"], -x["bitscore"], str(x["sseqid"])))
            filtered_per_q.append((qi_c, qh))

        if not filtered_per_q:
            return

        # Native C++ OpenMP exact alignment string + raw DP score emission (Pass 1 AND Pass 2 exact!)
        if need_bx_extra and p1_ctx is not None:
            _bind_dp_confidence(models, idx, None)
            ctx_cache: dict[int, tuple] = {}
            def _get_ctx(pid: int):
                if pid in ctx_cache:
                    return ctx_cache[pid]
                src = p2_ctx if (pid == 1 and p2_ctx is not None) else p1_ctx
                val = src() if callable(src) else src
                ctx_cache[pid] = val
                return val

            groups: dict[tuple[int, int, bool], list[dict]] = {}
            for _, qh in filtered_per_q:
                for h in qh:
                    pid = int(h.get("_src_pass", 0))
                    if pid == 1 and p2_ctx is None:
                        pid = 0
                    bi_h = blocks_by_id[int(h["block_id"])]
                    ch_h = bool(h.get("ch_j", use_joint_channel))
                    groups.setdefault((pid, bi_h, ch_h), []).append(h)

            for (pid, bi_h, ch_h), h_grp in groups.items():
                qd_g, qaj_g, qaz_g, qbi_g = _get_ctx(pid)
                blk_g = idx.blocks[bi_h]
                ha_g = blk_g.get_host_arrays()
                # Flatten unspliced hits (1 box each) and spliced hits (1 box per exon; O(L_exons) RAM!)
                flat_si: list[int] = []
                flat_ti: list[int] = []
                flat_po: list[int] = []
                flat_pl: list[int] = []
                flat_cap: list[int] = []
                hit_slices: list[tuple[int, int, list[tuple[int, int, int, int, int, int]] | None]] = []
                for h in h_grp:
                    sp_ex = h.get("_spliced_exons")
                    s_idx = len(flat_si)
                    if sp_ex and len(sp_ex) >= 2:
                        for ex_o, ex_l, _q0s, _q1s, _t0s, _t1s in sp_ex:
                            flat_si.append(int(h["si"]))
                            flat_ti.append(int(h["loc_ti"]))
                            flat_po.append(int(ex_o))
                            flat_pl.append(int(ex_l))
                            flat_cap.append(max(1, int(ex_l) // 3, int(_t1s - _t0s + 1)) + 16)
                        hit_slices.append((s_idx, len(flat_si), sp_ex))
                    else:
                        flat_si.append(int(h["si"]))
                        flat_ti.append(int(h["loc_ti"]))
                        flat_po.append(int(h["win_off"]))
                        flat_pl.append(int(h["win_len"]))
                        flat_cap.append(max(1, int(h["length"])) + 8)
                        hit_slices.append((s_idx, len(flat_si), None))
                pq_g = np.asarray(flat_si, dtype=np.int32)
                pt_g = np.asarray(flat_ti, dtype=np.int32)
                po_g = np.asarray(flat_po, dtype=np.int32)
                pl_g = np.asarray(flat_pl, dtype=np.int32)
                caps_g = np.asarray(flat_cap, dtype=np.int64)
                go_g = CALIBRATED_GO_J if ch_h else CALIBRATED_GO
                ge_g = CALIBRATED_GE_J if ch_h else CALIBRATED_GE
                fs_g = CALIBRATED_FS_J if ch_h else CALIBRATED_FS
                tb_g, sc_g, _, aln_g = fsw3_trace_alignment_batch_fast(
                    pq_g, pt_g, po_g, pl_g,
                    qd_g["s_offsets"], qd_g["q_aa"], qd_g["q_3di"], (qaj_g if ch_h else qaz_g), qbi_g,
                    ha_g["t_offsets"], ha_g["t_aa"], ha_g["t_3di"], ha_g["t_rvq"], ha_g["t_bias"],
                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                    go_g, ge_g, fs_g, CALIBRATED_STOP_PEN, q_stride=3,
                    q_3di_prof_flat=qd_g.get("q_3di_prof"),
                    q_tok_p3=(qd_g.get("_q_tok_p3") if getattr(idx, "has_tok_store", False) else None),
                    t_tok_p3=(ha_g if getattr(idx, "has_tok_store", False) else None),
                    want_strings=want_aln, want_mgf=False, aln_cap_hint=caps_g,
                )
                for j_h, h in enumerate(h_grp):
                    s0_i, s1_i, sp_ex = hit_slices[j_h]
                    if sp_ex is None:
                        h["score"] = raw_nats_to_halfbits(float(sc_g[s0_i]))
                        if want_aln and aln_g is not None and aln_g[s0_i][0]:
                            attach_alignment_fields(h, aln_g[s0_i][0], aln_g[s0_i][1])
                            h["_aln_ops"] = aln_g[s0_i][2]
                    else:
                        tot_sc_nats = float(sum(float(sc_g[s0_i + ex_k]) for ex_k in range(len(sp_ex))))
                        h["score"] = raw_nats_to_halfbits(tot_sc_nats)
                        if want_aln:
                            q_full, t_full, op_parts, exon_alns, _, _, _, _ = _stitch_spliced_exons(
                                sp_ex, tb_g, aln_g, s0_i, ha_g["t_aa"], int(ha_g["t_offsets"][int(h["loc_ti"])]),
                            )
                            if q_full:
                                attach_alignment_fields(h, q_full, t_full)
                                h["_aln_ops"] = np.concatenate(op_parts)
                                if exon_alns:
                                    h["_exon_alns"] = exon_alns
                blk_g.release_transient()
            ctx_cache.clear()

        for qi_c, qh in filtered_per_q:
            if want_qcovs:
                populate_union_qcovs(qh, key_fn=lambda d: int(d["g_ti"]))
            if want_a3m:
                if not qh:
                    continue
                n_hits_written += len(qh)
                q_nm = str(qh[0]["qseqid"])
                q_dna = raw_dna_seqs[qi_c] if (raw_dna_seqs is not None and qi_c < len(raw_dna_seqs)) else ""
                if q_dna and a3m_writer is not None:
                    for loc_tag, blk_s in build_blastx_a3m_blocks(q_nm, q_dna, qh, genetic_code=genetic_code):
                        a3m_writer.write_block(loc_tag, blk_s)
            else:
                for h in qh:
                    line = format_hit_line(h, cols)
                    if _emit_aln_ops:
                        _ops_a = h.get("_aln_ops")
                        _ops_s = "".join(str(int(v)) for v in _ops_a) if _ops_a is not None else ""
                        line = line + "\t" + _ops_s
                    if _emit_exons:
                        line = line + "\t" + _exon_column(h)
                    n_hits_written += 1
                    if out_fh is not None:
                        out_fh.write(line + "\n")
                    if keep_lines_in_mem:
                        out_lines.append(line)

    try:
        from itertools import chain
        span = chunk_nt if _is_swapped_nuc_override(_nuc_area_override) else query_span(dev, chunk_nt, 2)
        chunks = _sequence_chunks(query_fasta, span)
        first = next(chunks, None)
        prepared = None
        if first is not None:
            chunks = chain((first,), chunks)
        has_queries = first is not None
        retain_postings = isinstance(target_index, ParallaxIndex) or (has_queries and not first[1])
        if not has_queries or not idx.blocks:
            pass
        else:
            idx, prepared = prepare_inputs(
                idx, use_gpu, lambda: _encode_chunk(first[0]),
                device=models.device,
                model=models if use_joint_channel else None,
                profiles=n_iters > 1, dense=use_dense_prefilter,
            )
        del first
        readers = None
        if has_queries and e_work > float(evalue) and not _is_swapped_nuc_override(_nuc_area_override):
            readers = _compact.TraceReaders(idx.blocks, float(evalue), _e_seed_cap)
        blocks_by_id = {b.block_id: bi for bi, b in enumerate(idx.blocks)}
        blk_digs = [get_block_digests(b) for b in idx.blocks] if (has_queries and n_iters > 1 and use_joint_channel) else []

        def _prep_chunk(recs):
            nonlocal prepared
            if prepared is not None:
                result, prepared = prepared, None
                return result
            if use_gpu and len(idx.blocks) == 1:
                _release_dp_if_vram_tight(idx.blocks[0])
            return _encode_chunk(recs)

        multi_block = len(idx.blocks) > 1
        if not multi_block:
            blk = idx.blocks[0] if idx.blocks else None
            for recs, exhausted in chunks:
                if blk is None:
                    n_queries_total += len(recs); continue
                qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias = _prep_chunk(recs)
                if own_model and (exhausted or xp.cuda is driver):
                    models.runner = None
                q_gpu = _upload_q(qdata, q_alpha_joint, q_alpha_pref, q_bias)
                r1_seed_c1 = [] if (n_iters > 1 and e_work > _e_seed_cap) else None
                chained_r1 = _run_bx_pass_chunk(qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias, q_gpu, seed_hits_out=r1_seed_c1)
                chained_all = _refine_bx_chunk(chained_r1, qdata, q_alpha_joint, q_bias, q_gpu_0=q_gpu, r1_seed_hits=r1_seed_c1[0] if r1_seed_c1 else None, release_runner_after=exhausted)
                del q_gpu
                _emit_chunk(
                    chained_all,
                    p1_ctx=(qdata, q_alpha_joint, q_alpha_zero, q_bias) if need_bx_extra else None,
                    p2_ctx=_last_p2_ctx[0] if need_bx_extra else None,
                    raw_dna_seqs=([sq for _, sq in recs] if want_a3m else None),
                )
                del qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias, chained_r1, chained_all
        else:
            chunk_iter = (records for records, _ in chunks)
            first_recs = next(chunk_iter, None)
            if first_recs is None:
                pass
            else:
                second_recs = next(chunk_iter, None)
                if second_recs is None:
                    qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias = _prep_chunk(first_recs)
                    if own_model:
                        models.runner = None
                    q_gpu = _upload_q(qdata, q_alpha_joint, q_alpha_pref, q_bias)
                    r1_seed_c2 = [] if (n_iters > 1 and e_work > _e_seed_cap) else None
                    merged_r1 = _run_bx_pass_chunk(qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias, q_gpu, seed_hits_out=r1_seed_c2)
                    merged_all = _refine_bx_chunk(merged_r1, qdata, q_alpha_joint, q_bias, q_gpu_0=q_gpu, r1_seed_hits=r1_seed_c2[0] if r1_seed_c2 else None, release_runner_after=True)
                    del q_gpu
                    _emit_chunk(
                        merged_all,
                        p1_ctx=(qdata, q_alpha_joint, q_alpha_zero, q_bias) if need_bx_extra else None,
                        p2_ctx=_last_p2_ctx[0] if need_bx_extra else None,
                        raw_dna_seqs=([sq for _, sq in first_recs] if want_a3m else None),
                    )
                    del qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias, merged_r1, merged_all
                else:
                    # Multi-block AND multi-chunk: encode queries once to $TMPDIR, iterate block-outer
                    # across ALL chunks for BOTH Pass 1 AND Pass 2 (each block loads once per stage).
                    def _all_chunks():
                        yield first_recs
                        yield second_recs
                        yield from chunk_iter
                    with tempfile.TemporaryDirectory(prefix="parallax_qenc_") as td_str:
                        td = Path(td_str)
                        cached = {}
                        n_chunks = 0
                        chunk_nqs: list[int] = []
                        for ci, recs in enumerate(_all_chunks()):
                            qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias = _prep_chunk(recs)
                            save_d = {
                                "q_nt_lens": qdata["q_nt_lens"], "s_lens": qdata["s_lens"],
                                "s_offsets": qdata["s_offsets"], "q_aa": qdata["q_aa"],
                                "q_3di": qdata["q_3di"], "q_conf": qdata["q_conf"],
                                "q_encoded_mask": qdata["q_encoded_mask"],
                                "q_alpha_joint": q_alpha_joint, "q_alpha_pref": q_alpha_pref,
                                "q_bias": q_bias, "win_q_idx": qdata["win_q_idx"],
                                "win_q_off": qdata["win_q_off"], "win_q_len": qdata["win_q_len"],
                            }
                            if use_dense_prefilter and use_joint_channel:
                                save_d["win_pooled"] = qdata["win_pooled"]
                                save_d["win_frame_conf"] = qdata["win_frame_conf"]
                                if qdata.get("win_mid_pooled") is not None:
                                    save_d["win_mid_pooled"] = qdata["win_mid_pooled"]
                            if qdata.get("q_dna_flat") is not None and qdata.get("q_dna_offsets") is not None:
                                save_d["q_dna_offsets"] = qdata["q_dna_offsets"]
                                save_d["q_dna_flat"] = qdata["q_dna_flat"]
                            if qdata.get("q_3di_prof") is not None:
                                save_d["q_3di_prof"] = qdata["q_3di_prof"]
                            if qdata.get("_q_tok_p3") is not None:
                                save_d["q_z_i8"] = qdata["_q_tok_p3"]["q_z_i8"]
                                save_d["q_phi_u8"] = qdata["_q_tok_p3"]["q_phi_u8"]
                                save_d["q_tok_bias_u8"] = qdata["_q_tok_p3"]["q_tok_bias_u8"]
                                if "q_dm_i8" in qdata["_q_tok_p3"] and "q_dp_i8" in qdata["_q_tok_p3"]:
                                    save_d["q_dm_i8"] = qdata["_q_tok_p3"]["q_dm_i8"]
                                    save_d["q_dp_i8"] = qdata["_q_tok_p3"]["q_dp_i8"]
                                if "q_dm_raw_i8" in qdata["_q_tok_p3"] and "q_dp_raw_i8" in qdata["_q_tok_p3"]:
                                    save_d["q_dm_raw_i8"] = qdata["_q_tok_p3"]["q_dm_raw_i8"]
                                    save_d["q_dp_raw_i8"] = qdata["_q_tok_p3"]["q_dp_raw_i8"]
                            cached["q", ci] = QueryColumns(td / f"q_{ci}.dat", save_d)
                            (td / f"n_{ci:06d}.json").write_text(json.dumps(qdata["q_names"]))
                            if want_a3m:
                                (td / f"dna_{ci:06d}.json").write_text(json.dumps([sq for _, sq in recs]))
                            chunk_nqs.append(len(recs))
                            n_chunks += 1
                            del qdata, q_alpha_joint, q_alpha_zero, q_bias, save_d
                        if own_model:
                            models.runner = None

                        def _load_chunk_npz(prefix: str, ci_i: int):
                            zf = cached[prefix, ci_i]
                            if True:
                                qd = {
                                    "q_names": json.loads((td / f"n_{prefix}_{ci_i:06d}.json").read_text()) if prefix != "q" else json.loads((td / f"n_{ci_i:06d}.json").read_text()),
                                    "q_nt_lens": zf["q_nt_lens"], "s_lens": zf["s_lens"],
                                    "q_dna_offsets": zf["q_dna_offsets"] if "q_dna_offsets" in zf.files else None,
                                    "q_dna_flat": zf["q_dna_flat"] if "q_dna_flat" in zf.files else None,
                                    "s_offsets": zf["s_offsets"], "q_aa": zf["q_aa"],
                                    "q_3di": zf["q_3di"],
                                    "q_conf": zf["q_conf"] if "q_conf" in zf.files else np.ones(len(zf["q_aa"]), dtype=np.float32),
                                    "q_encoded_mask": zf["q_encoded_mask"] if "q_encoded_mask" in zf.files else np.ones(len(zf["q_aa"]), dtype=np.uint8),
                                    "q_3di_prof": zf["q_3di_prof"] if "q_3di_prof" in zf.files else None,
                                    "win_q_idx": zf["win_q_idx"], "win_q_off": zf["win_q_off"],
                                    "win_q_len": zf["win_q_len"],
                                    "win_pooled": zf["win_pooled"] if "win_pooled" in zf.files else np.empty((0, 3, 1), dtype=np.float32),
                                    "win_mid_pooled": zf["win_mid_pooled"] if "win_mid_pooled" in zf.files else None,
                                    "win_frame_conf": zf["win_frame_conf"] if "win_frame_conf" in zf.files else np.empty((0, 3), dtype=np.float32),
                                    "win_fold_nt_len": zf["win_fold_nt_len"] if "win_fold_nt_len" in zf.files else None,
                                    "_prewhitened_3f_top": zf["_prewhitened_3f_top"] if "_prewhitened_3f_top" in zf.files else None,
                                    "_prewhitened_3f_mid": zf["_prewhitened_3f_mid"] if "_prewhitened_3f_mid" in zf.files else None,
                                }
                                qaj = zf["q_alpha_joint"]
                                qap = zf["q_alpha_pref"] if "q_alpha_pref" in zf.files else qaj
                                qbi = zf["q_bias"]
                                _tm_ld = tok_manifold_for_index(models, idx)
                                if _tm_ld is not None and "q_z_i8" in zf.files:
                                    _cc_ld = max(0.1, float(getattr(models, "c_cal", 0.6826)))
                                    qd["_q_tok_p3"] = {
                                        "q_z_i8": zf["q_z_i8"],
                                        "q_phi_u8": zf["q_phi_u8"],
                                        "q_tok_bias_u8": zf["q_tok_bias_u8"],
                                        "cb_i8": _tm_ld.cb_i8,
                                        "c256_f32": _tm_ld.c256_f32,
                                        "exp_prof_lut": _tm_ld.exp_prof_lut,
                                        "phi_t_lut8": _tm_ld.phi_t_lut8(_cc_ld),
                                        "w_tok": float(_tm_ld.w_tok_star),
                                        "kappa_over_denom": float(_tm_ld.kappa_over_q_cb),
                                        "psi_tok": float(_tm_ld.psi_star),
                                        **({"q_dm_i8": zf["q_dm_i8"], "q_dp_i8": zf["q_dp_i8"]} if ("q_dm_i8" in zf.files and "q_dp_i8" in zf.files) else {}),
                                        **({"q_dm_raw_i8": zf["q_dm_raw_i8"], "q_dp_raw_i8": zf["q_dp_raw_i8"]} if ("q_dm_raw_i8" in zf.files and "q_dp_raw_i8" in zf.files) else {}),
                                    }
                            if _nuc_area_override is not None:
                                if _nuc_area_override[0] == "swapped_tblastn":
                                    qd["_nuc_area_override"] = _nuc_area_override
                                else:
                                    _qmap = _nuc_area_override[3]
                                    _qarr = np.array([int(_qmap[nm]) for nm in qd["q_names"]], dtype=np.int32)
                                    qd["_nuc_area_override"] = ("tblastx", float(_nuc_area_override[1]), int(_nuc_area_override[2]), _qarr, _nuc_area_override[4], bool(_nuc_area_override[5]), int(_nuc_area_override[6]), *_nuc_area_override[7:])
                            return qd, qaj, qap, np.zeros_like(qaj), qbi

                        # Keep one immutable slice per nonempty slab/chunk. No pass
                        # reads prior results to append to them. Query metadata is
                        # shared with the encoded input and never duplicated here.
                        slices = {}

                        def _save_slice(label, ci, bi, table):
                            if len(table.rows):
                                path = td / f"{label}_{ci:06d}_{bi:04d}.npz"
                                np.savez(path, starts=table.starts, rows=table.rows, scores=table.scores)
                                slices.setdefault((label, ci), []).append((bi, path))

                        def _load_hits(label, ci, prefix="q"):
                            name = f"n_{ci:06d}.json" if prefix == "q" else f"n_{prefix}_{ci:06d}.json"
                            names = json.loads((td / name).read_text())
                            lengths = cached[prefix, ci]["q_nt_lens"]
                            result = _compact.JoinedChains(len(names), k_work)
                            for bi, path in slices.get((label, ci), ()):
                                with np.load(path) as z:
                                    result.add(_compact.Chains(idx.blocks[bi], names, lengths,
                                                               z["starts"], z["rows"], z["scores"]))
                            return result

                        def _run_block_outer_pass(prefix: str, chunk_ids: list[int], out_h_prefix: str, prev_by_ci_bi=None, pass2_joint_only: bool = False, skip_by_ci_bi=None, out_seed_prefix: str | None = None):
                            t_mp0 = time.perf_counter()
                            _mc_swp = _is_swapped_nuc_override(_nuc_area_override)
                            _bx_sp_mc = 3 * SPARSE_TOP_K
                            _bx_dn_mc = 2 * _bx_sp_mc
                            k_sp_g = min(idx.n_targets, max(_bx_sp_mc, k_work)) if _mc_swp else min(int(idx.n_targets), 4 * _bx_sp_mc)
                            k_sp_init = k_sp_g if _mc_swp else min(idx.n_targets, _bx_sp_mc)
                            k_dn_g = min(idx.n_targets, _bx_dn_mc)
                            _sp_g = choose_block_seed_params(idx.total_aa)
                            _ban_g = _get_ban_masks(idx, dev if use_gpu else None, models)
                            chunk_vws: dict[int, np.ndarray] = {}
                            for ci in chunk_ids:
                                zf = cached[prefix, ci]
                                wp = zf["win_pooled"] if "win_pooled" in zf.files else np.empty((0, 3, 1), dtype=np.float32)
                                wh = (np.linalg.norm(wp, axis=2) > 1e-6).any(axis=1) if (use_dense_prefilter and use_joint_channel and len(wp) > 0) else np.zeros(0, dtype=bool)
                                chunk_vws[ci] = np.nonzero(wh)[0] if len(wh) else np.empty(0, dtype=np.int64)
                            # Stage 1 (block-outer): prefilter ALL chunks against each block once!
                            for bi, (blk, t_gpu_b) in enumerate(_stream.staged_blocks(idx, dev if use_gpu else None, models)):
                                csr_g_b = blk.get_gpu_csr(dev, seed_params=_sp_g, ban_masks=_ban_g, store=t_gpu_b, models=models, retain=len(chunk_ids) > 1) if (use_gpu and t_gpu_b is not None) else None
                                for ci in chunk_ids:
                                    qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias = _load_chunk_npz(prefix, ci)
                                    W_ch = len(qdata["win_q_idx"])
                                    vw = chunk_vws[ci]
                                    pf_d = {}
                                    if W_ch > 0 and blk.n_targets > 0:
                                        q_gpu = _upload_q(qdata, q_alpha_joint, q_alpha_pref, q_bias) if csr_g_b else None
                                        ct_b, cs_b = _block_prefilter(
                                            blk, models, (qdata['win_q_idx'], qdata['win_q_off'], qdata['win_q_len']),
                                            (qdata['s_offsets'], qdata['q_aa'], qdata['q_3di'],
                                             q_alpha_pref if use_joint_channel else q_alpha_zero, q_bias),
                                            min(blk.n_targets, k_sp_g), not pass2_joint_only, use_joint_channel, 3,
                                            csr_g_b, q_gpu, t_gpu_b, host=prefilter_unified_fast,
                                            seed_params=_sp_g, ban_masks=_ban_g, q_3di_prof=qdata.get('q_3di_prof'),
                                        )
                                        pf_d["ct"] = ct_b; pf_d["cs"] = cs_b
                                        if use_joint_channel and not _is_swapped_nuc_override(_nuc_area_override) and qdata.get('q_3di_prof') is not None:
                                            _nbi_mc, _nbs_mc = _block_prefilter(
                                                blk, models, (qdata['win_q_idx'], qdata['win_q_off'], qdata['win_q_len']),
                                                (qdata['s_offsets'], qdata['q_aa'], qdata['q_3di'], q_alpha_pref, q_bias),
                                                min(blk.n_targets, k_dn_g), False, True, 3,
                                                csr_g_b, q_gpu, t_gpu_b, host=prefilter_unified_fast,
                                                seed_params=_sp_g, ban_masks=_ban_g, q_3di_prof=qdata.get('q_3di_prof'), nb_only=True,
                                            )
                                            pf_d["nbi"] = _nbi_mc; pf_d["nbs"] = _nbs_mc
                                        del q_gpu
                                    if len(vw) > 0 and blk.n_targets > 0:
                                        if _is_swapped_nuc_override(_nuc_area_override):
                                            _sw_w, _sw_t = blk.dense_topk_windows_per_target(qdata["win_pooled"][vw], SPARSE_TOP_K, device=dev)
                                            pf_d["sw_w"] = vw[_sw_w].astype(np.int32); pf_d["sw_t"] = _sw_t.astype(np.int32)
                                        else:
                                            di_b, ds_b = blk.dense_topk_windows(qdata["win_pooled"][vw], min(blk.n_targets, k_dn_g), device=dev, return_scores=True, fold_manifold=getattr(models, "fold_manifold", None))
                                            pf_d["di"] = di_b; pf_d["ds"] = ds_b
                                            _fmm_mc = getattr(models, "fold_manifold_mid", None)
                                            _mv_mc = blk.get_mid_view(_fmm_mc) if (_fmm_mc is not None and hasattr(blk, "get_mid_view")) else None
                                            _wmp_mc = qdata.get("win_mid_pooled")
                                            if _mv_mc is not None and _wmp_mc is not None and len(_wmp_mc) == len(qdata["win_pooled"]):
                                                mi_b, ms_b = _fmm_mc.dense_topk_windows_whitened(_wmp_mc[vw], _mv_mc, min(blk.n_targets, k_dn_g), device=dev, return_scores=True)
                                                pf_d["mi"] = mi_b; pf_d["ms"] = ms_b
                                    np.savez(td / f"pf_{prefix}_{bi:04d}_{ci:06d}.npz", **pf_d)
                                    del qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias, pf_d
                                blk.release_transient()
                                del t_gpu_b, csr_g_b
                            # Merge per-chunk global top-K + optional prev_surv!
                            for ci in chunk_ids:
                                sparse, dense, dense_mid_mc = BlockTopK(k_sp_g), BlockTopK(k_dn_g), BlockTopK(k_dn_g)
                                nb_sparse_mc = BlockTopK(k_dn_g)
                                sw_by_bi = {}
                                for bi in range(len(idx.blocks)):
                                    pfp = td / f"pf_{prefix}_{bi:04d}_{ci:06d}.npz"
                                    with np.load(pfp) as pz:
                                        if "ct" in pz.files: sparse.add(bi, pz["ct"], pz["cs"])
                                        if "di" in pz.files: dense.add(bi, pz["di"], pz["ds"])
                                        if "mi" in pz.files: dense_mid_mc.add(bi, pz["mi"], pz["ms"])
                                        if "nbi" in pz.files: nb_sparse_mc.add(bi, pz["nbi"], pz["nbs"])
                                        if "sw_w" in pz.files:
                                            sw_by_bi[bi] = pfp
                                    if bi not in sw_by_bi:
                                        pfp.unlink(missing_ok=True)
                                g_sp_b, g_sp_t = sparse.result()
                                g_dn_b, g_dn_t = dense.result()
                                g_dnm_mc_b, g_dnm_mc_t = dense_mid_mc.result()
                                g_nbmc_b, g_nbmc_t = nb_sparse_mc.result()
                                qd_mc = None
                                _sp_cap_mc, _nb_cap_mc = None, None
                                if not _is_swapped_nuc_override(_nuc_area_override):
                                    qd_mc, qaj_mc, qap_mc, qaz_mc, qbi_mc = _load_chunk_npz(prefix, ci)
                                    _sp_cap_mc, _nb_cap_mc = _window_sparse_and_nb_caps(qd_mc, _bx_sp_mc, models, idx)
                                    if _nb_cap_mc is not None and g_nbmc_t.size > 0:
                                        g_nbmc_t = _mask_topk_by_window_cap(g_nbmc_t, _nb_cap_mc)
                                    if len(chunk_vws[ci]) > 0:
                                        _kw_mc = _window_dense_k_cap(qd_mc, chunk_vws[ci], _bx_dn_mc, models, idx)
                                        g_dn_t = _mask_topk_by_window_cap(g_dn_t, _kw_mc)
                                        g_dnm_mc_t = _mask_topk_by_window_cap(g_dnm_mc_t, _kw_mc)
                                _kw_mc_sp = np.clip(_sp_cap_mc, 1, max(1, g_sp_t.shape[1])).astype(np.int32) if (_sp_cap_mc is not None and g_sp_t.size > 0) else None
                                if g_sp_t.size > 0 and (
                                    (_kw_mc_sp is not None and np.any((_kw_mc_sp < g_sp_t.shape[1]) & (g_sp_t[np.arange(len(g_sp_t)), _kw_mc_sp - 1] >= 0)))
                                    or (_kw_mc_sp is None and g_sp_t.shape[1] > k_sp_init and np.any(g_sp_t[:, k_sp_init - 1] >= 0))
                                ):
                                    if qd_mc is None:
                                        qd_mc, qaj_mc, qap_mc, qaz_mc, qbi_mc = _load_chunk_npz(prefix, ci)
                                    qg_mc = _upload_q(qd_mc, qaj_mc, qap_mc, qbi_mc) if use_gpu else None
                                    _wt_mc = compute_tau_pairs_cpu(qd_mc["win_q_idx"], qd_mc["win_q_off"], qd_mc["win_q_len"], qd_mc["s_offsets"], qd_mc["q_aa"], False)
                                    _fm_mc = getattr(models, "fold_manifold", None)
                                    _hfm_mc = bool(use_joint_channel and use_dense_prefilter and _fm_mc is not None and all(_fm_mc.supports_block(_b0) for _b0 in idx.blocks))
                                    _bnf_mc = _fm_mc.corrob_cal(False)[2] if _hfm_mc else max(1.0, min(2.0, float(getattr(models, "m_eff_blastx", 2.0)) if use_joint_channel else 1.0))
                                    _thr_mc = min(e_work, 1e-3)
                                    def _eval_sat_mc(sat_w, sat_b, sat_t):
                                        _bind_dp_confidence(models, idx, dev if use_gpu else None)
                                        out_n = np.zeros(len(sat_w), dtype=bool)
                                        for _bi in np.unique(sat_b):
                                            _bi_i = int(_bi)
                                            if _bi_i < 0: continue
                                            _sel = np.nonzero(sat_b == _bi_i)[0]
                                            _w_s = sat_w[_sel]; _t_s = sat_t[_sel].astype(np.int32)
                                            _q_s = qd_mc["win_q_idx"][_w_s].astype(np.int32)
                                            _o_s = qd_mc["win_q_off"][_w_s].astype(np.int32)
                                            _l_s = qd_mc["win_q_len"][_w_s].astype(np.int32)
                                            _blk_s = idx.blocks[_bi_i]
                                            _ha_s, _tg_s = selected_arrays(_blk_s, dev if use_gpu else None, _t_s, models=models)
                                            if use_gpu and (_tg_s is not None) and (qg_mc is not None):
                                                _se_s, _sj_s = fsw3_dual_score_batch_cuda(
                                                    _q_s, _t_s, _o_s, _l_s, qg_mc, _tg_s, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                                                    CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS, CALIBRATED_STOP_PEN, False, use_joint_channel,
                                                    go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=CALIBRATED_FS_J,
                                                )
                                            else:
                                                _se_s, _sj_s = fsw3_dual_score_batch_cpu(
                                                    _q_s, _t_s, _o_s, _l_s, qd_mc["s_offsets"], qd_mc["q_aa"], qd_mc["q_3di"],
                                                    qaj_mc if use_joint_channel else qaz_mc, qbi_mc,
                                                    _ha_s["t_offsets"], _ha_s["t_aa"], _ha_s["t_3di"], _ha_s["t_rvq"], _ha_s["t_bias"],
                                                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                                                    CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS, CALIBRATED_STOP_PEN, False, use_joint_channel,
                                                    q_3di_prof_flat=qd_mc["q_3di_prof"],
                                                    go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=CALIBRATED_FS_J, force_fp32=True,
                                                    q_tok_p3=(qd_mc.get("_q_tok_p3") if getattr(idx, "has_tok_store", False) else None),
                                                    t_tok_p3=(_ha_s if getattr(idx, "has_tok_store", False) else None),
                                                )
                                            _tau_mc_s = np.maximum(_wt_mc[_w_s], _blk_s.get_target_tau()[_t_s]) if getattr(idx, "has_tok_store", False) else _wt_mc[_w_s]
                                            _inv_s = 1.0 / np.sqrt(np.maximum(1.0, _tau_mc_s))
                                            _ae_s = _calc_bx_areas_for_pairs(_q_s, _t_s, qd_mc, _ha_s, _blk_s, idx, cal_e.K0, cal_e.h_entropy)
                                            _ev_s = clamped_exp_evalue(_bnf_mc * cal_e.K0 * _ae_s, (cal_e.lam0 * _inv_s) * _se_s)
                                            if use_joint_channel:
                                                _aj_s = _calc_bx_areas_for_pairs(_q_s, _t_s, qd_mc, _ha_s, _blk_s, idx, cal_j.K0, cal_j.h_entropy)
                                                _tm_sat_mc = tok_manifold_for_index(models, idx)
                                                _lj_mc = cal_j.lam0 * (_tm_sat_mc.gapped_lam_scale if (getattr(idx, 'has_tok_store', False) and _tm_sat_mc is not None) else 1.0)
                                                _ev_s = np.minimum(_ev_s, clamped_exp_evalue(_bnf_mc * cal_j.K0 * _aj_s, (_lj_mc * _inv_s) * _sj_s))
                                            out_n[_sel] = _ev_s <= _thr_mc
                                            _blk_s.release_transient()
                                        return out_n
                                    g_sp_b, g_sp_t = _apply_multiblock_adaptive_extension(g_sp_b, g_sp_t, k_sp_init, _eval_sat_mc, k_init_w=_sp_cap_mc)
                                    del qaj_mc, qap_mc, qaz_mc, qbi_mc, qg_mc
                                elif _sp_cap_mc is not None and g_sp_t.size > 0:
                                    g_sp_b = _mask_topk_by_window_cap(g_sp_b, _sp_cap_mc)
                                    g_sp_t = _mask_topk_by_window_cap(g_sp_t, _sp_cap_mc)
                                _wmap_ci = None
                                _ps_ci_disk = None
                                if prev_by_ci_bi == "disk":
                                    _bp_p = td / f"bary_{prefix}_{ci:06d}.npz"
                                    if _bp_p.exists():
                                        with np.load(_bp_p) as _zb:
                                            _ps_ci_disk = (_zb["bi"].copy(), _zb["nsi"].copy(), _zb["ti"].copy(), _zb["wo"].copy())
                                        _bp_p.unlink(missing_ok=True)
                                has_prev_ci = (_ps_ci_disk is not None and len(_ps_ci_disk[0]) > 0) or (isinstance(prev_by_ci_bi, dict) and bool(prev_by_ci_bi.get(ci)))
                                if has_prev_ci:
                                    if qd_mc is None:
                                        qd_mc, _, _, _, _ = _load_chunk_npz(prefix, ci)
                                    _wmap_ci = {(int(qd_mc["win_q_idx"][wi]), int(qd_mc["win_q_off"][wi])): wi for wi in range(len(qd_mc["win_q_idx"]))}
                                vw = chunk_vws[ci]
                                for bi in range(len(idx.blocks)):
                                    pw_l, pt_l = [], []
                                    if g_sp_b.size > 0:
                                        m_sp = (g_sp_b == bi) & (g_sp_t >= 0)
                                        if m_sp.any():
                                            wi_s, _ = np.nonzero(m_sp)
                                            pw_l.append(wi_s.astype(np.int32)); pt_l.append(g_sp_t[m_sp].astype(np.int32))
                                    if bi in sw_by_bi:
                                        with np.load(sw_by_bi[bi]) as pz:
                                            _sw_w, _sw_t = pz["sw_w"], pz["sw_t"]
                                        sw_by_bi[bi].unlink(missing_ok=True)
                                        if len(_sw_w) > 0:
                                            pw_l.append(_sw_w); pt_l.append(_sw_t)
                                    else:
                                        if g_dn_b.size > 0:
                                            m_dn = (g_dn_b == bi) & (g_dn_t >= 0)
                                            if m_dn.any():
                                                wi_d, _ = np.nonzero(m_dn)
                                                pw_l.append(vw[wi_d].astype(np.int32)); pt_l.append(g_dn_t[m_dn].astype(np.int32))
                                        if g_dnm_mc_b.size > 0:
                                            m_dnm_mc = (g_dnm_mc_b == bi) & (g_dnm_mc_t >= 0)
                                            if m_dnm_mc.any():
                                                wi_dm_mc, _ = np.nonzero(m_dnm_mc)
                                                pw_l.append(vw[wi_dm_mc].astype(np.int32)); pt_l.append(g_dnm_mc_t[m_dnm_mc].astype(np.int32))
                                    if g_nbmc_b.size > 0:
                                        m_nbmc = (g_nbmc_b == bi) & (g_nbmc_t >= 0)
                                        if m_nbmc.any():
                                            wi_nbmc, _ = np.nonzero(m_nbmc)
                                            pw_l.append(wi_nbmc.astype(np.int32)); pt_l.append(g_nbmc_t[m_nbmc].astype(np.int32))
                                    if _wmap_ci is not None:
                                        if _ps_ci_disk is not None:
                                            _m_bd = (_ps_ci_disk[0] == bi)
                                            if np.any(_m_bd):
                                                _nsi_d = _ps_ci_disk[1][_m_bd]; _ti_d = _ps_ci_disk[2][_m_bd]; _wo_d = _ps_ci_disk[3][_m_bd]
                                                pw_ps = np.array([_wmap_ci.get((int(a), int(b)), -1) for a, b in zip(_nsi_d.tolist(), _wo_d.tolist())], dtype=np.int32)
                                                ok_ps = pw_ps >= 0
                                                if np.any(ok_ps):
                                                    pw_l.append(pw_ps[ok_ps]); pt_l.append(_ti_d[ok_ps].astype(np.int32))
                                        elif isinstance(prev_by_ci_bi, dict) and prev_by_ci_bi[ci].get(bi):
                                            pl_b = prev_by_ci_bi[ci][bi]
                                            pw_ps = np.array([_wmap_ci.get((x[0], x[2]), -1) for x in pl_b], dtype=np.int32)
                                            pt_ps = np.array([x[1] for x in pl_b], dtype=np.int32)
                                            ok_ps = pw_ps >= 0
                                            if np.any(ok_ps):
                                                pw_l.append(pw_ps[ok_ps]); pt_l.append(pt_ps[ok_ps])
                                    if pw_l:
                                        np.savez(td / f"ps_{prefix}_{bi:04d}_{ci:06d}.npz", pw=np.concatenate(pw_l), pt=np.concatenate(pt_l))
                                del qd_mc, _ps_ci_disk
                            t_accum["t_prefilter_s"] += time.perf_counter() - t_mp0
                            # Stage 2 (block-outer): DP + Layer-2 + Layer-3 + Traceback across ALL chunks per block once!
                            for bi, blk in enumerate(idx.blocks):
                                for ci in chunk_ids:
                                    psp = td / f"ps_{prefix}_{bi:04d}_{ci:06d}.npz"
                                    if not psp.exists():
                                        continue
                                    with np.load(psp) as pz:
                                        pw, pt = pz["pw"], pz["pt"]
                                    psp.unlink(missing_ok=True)
                                    qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias = _load_chunk_npz(prefix, ci)
                                    pq = qdata["win_q_idx"][pw].astype(np.int32)
                                    po = qdata["win_q_off"][pw].astype(np.int32)
                                    pl = qdata["win_q_len"][pw].astype(np.int32)
                                    keep = _stream.unique_rows((pq, pt, po), dev if use_gpu else None)
                                    q_gpu = _upload_q(qdata, q_alpha_joint, q_alpha_pref, q_bias)
                                    if skip_by_ci_bi == "disk":
                                        _sk_p = td / f"sk_{prefix}_{bi:04d}_{ci:06d}.npy"
                                        if _sk_p.exists():
                                            sk_cb = np.load(_sk_p)
                                            _sk_p.unlink(missing_ok=True)
                                        else:
                                            sk_cb = None
                                    else:
                                        sk_cb = skip_by_ci_bi.get(ci, {}).get(bi) if isinstance(skip_by_ci_bi, dict) else None
                                    bh = _search_chunk_against_block(
                                        qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias,
                                        blk, idx, models, e_work, k_work,
                                        use_joint_channel, use_dense_prefilter, use_layer2_comp, use_layer3_rev,
                                        q_gpu, use_gpu, t_accum,
                                        preselected=(pw[keep], pq[keep], pt[keep], po[keep], pl[keep]),
                                        pass2_joint_only=pass2_joint_only,
                                        skip_keys=sk_cb,
                                        k_cert=int(max_target_seqs),
                                        seed_ev_cert=(float(inc_ev_eff) if (n_iters > 1 and not pass2_joint_only) else 0.0),
                                    )
                                    if out_seed_prefix is not None:
                                        bh_s = _filter_windows_evalue(bh, _e_seed_cap)
                                        ch_s = _chain_and_emit_chunk(
                                            bh_s, qdata, q_alpha_joint, q_alpha_zero, q_bias,
                                            idx, models, q_gpu, use_gpu, k_work, eff_max_hsps,
                                            release_multi_block=False, packed=True,
                                        )
                                        _save_slice(out_seed_prefix, ci, bi, ch_s)
                                        del ch_s, bh_s
                                    ch_b = _chain_and_emit_chunk(
                                        bh, qdata, q_alpha_joint, q_alpha_zero, q_bias,
                                        idx, models, q_gpu, use_gpu, k_work, eff_max_hsps,
                                        release_multi_block=False, packed=True,
                                    )
                                    _save_slice(out_h_prefix, ci, bi, ch_b)
                                    del q_gpu, qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias, bh, ch_b
                                blk.release_transient()

                        # Pass 1 (block-outer across all chunks -> each block loads ONCE!)
                        _mc_seed_pfx = "hs1" if (n_iters > 1 and use_joint_channel and e_work > _e_seed_cap) else None
                        _run_block_outer_pass("q", list(range(n_chunks)), "h1", out_seed_prefix=_mc_seed_pfx)
                        pr_meta_by_ci = {}

                        # Pass 2..n_iters (block-outer across all active chunks -> each block loads ONCE per stage!)
                        if n_iters > 1 and use_joint_channel:
                            _w3_mc = float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX))
                            _cc_mc = max(0.1, float(getattr(models, "c_cal", 0.6826)))
                            seed_guar_mc = [[[] for _ in range(chunk_nqs[ci])] for ci in range(n_chunks)]
                            prev_sigs_mc = [[b"" for _ in range(chunk_nqs[ci])] for ci in range(n_chunks)]
                            act_cand_mc = [list(range(chunk_nqs[ci])) for ci in range(n_chunks)]
                            for _it in range(2, n_iters + 1):
                                active_chunks = []
                                mc_bary_seeds = []
                                mc_bary_meta = []
                                mc_blk_digs = None
                                _MC_BARY_WAVE_LOCI = 4096

                                def _flush_mc_bary_wave() -> None:
                                    if not mc_bary_seeds or mc_blk_digs is None:
                                        mc_bary_seeds.clear(); mc_bary_meta.clear()
                                        return
                                    from ._iterative import _retrieve_locus_fm_barycenters
                                    mc_bm = _retrieve_locus_fm_barycenters(
                                        mc_bary_seeds, idx, models, mc_blk_digs,
                                        use_dense_prefilter=use_dense_prefilter,
                                    )
                                    if mc_bm is not None:
                                        gb_m, gt_m = mc_bm
                                        by_ci: dict[int, tuple[list[int], list[int], list[int], list[int]]] = {}
                                        for m_i, (ci_m, ov_w_m) in enumerate(mc_bary_meta):
                                            acc = by_ci.setdefault(ci_m, ([], [], [], []))
                                            bi_row = gb_m[m_i]; ti_row = gt_m[m_i]
                                            ok_m = (bi_row >= 0) & (ti_row >= 0)
                                            if not np.any(ok_m):
                                                continue
                                            bi_v = bi_row[ok_m].tolist(); ti_v = ti_row[ok_m].tolist()
                                            for nsi_w, wo_w, _ in ov_w_m:
                                                n_v = len(ti_v)
                                                acc[0].extend(bi_v); acc[1].extend([nsi_w] * n_v)
                                                acc[2].extend(ti_v); acc[3].extend([wo_w] * n_v)
                                        for ci_m, (bl, nl, tl, wl) in by_ci.items():
                                            _bp_p = td / f"bary_{pfx}_{ci_m:06d}.npz"
                                            bi_a = np.asarray(bl, dtype=np.int32); nsi_a = np.asarray(nl, dtype=np.int32)
                                            ti_a = np.asarray(tl, dtype=np.int32); wo_a = np.asarray(wl, dtype=np.int32)
                                            if _bp_p.exists():
                                                with np.load(_bp_p) as _z0:
                                                    bi_a = np.concatenate((_z0["bi"], bi_a))
                                                    nsi_a = np.concatenate((_z0["nsi"], nsi_a))
                                                    ti_a = np.concatenate((_z0["ti"], ti_a))
                                                    wo_a = np.concatenate((_z0["wo"], wo_a))
                                            np.savez(_bp_p, bi=bi_a, nsi=nsi_a, ti=ti_a, wo=wo_a)
                                    mc_bary_seeds.clear(); mc_bary_meta.clear()
                                pfx = f"q{_it}"
                                hpfx = f"h{_it}"
                                for ci in range(n_chunks):
                                    if not act_cand_mc[ci]:
                                        continue
                                    qd0, qaj0, qap0, _, qb0 = _load_chunk_npz("q", ci)
                                    if qd0.get("q_3di_prof") is None:
                                        continue
                                    qcur_p = td / f"qcur_{ci:06d}.npz"
                                    _qtok0 = qd0.get("_q_tok_p3")
                                    _qtok_cur = _qtok0
                                    if qcur_p.exists():
                                        with np.load(qcur_p) as zc:
                                            q3_c = zc["q_3di"].copy(); qp_c = zc["q_3di_prof"].copy()
                                            qaj_c = zc["q_alpha_joint"].copy(); qb_c = zc["q_bias"].copy()
                                            if _qtok0 is not None and "q_z_i8" in zc:
                                                _qtok_cur = {**_qtok0, "q_z_i8": zc["q_z_i8"].copy(), "q_phi_u8": zc["q_phi_u8"].copy(), "q_tok_bias_u8": zc["q_tok_bias_u8"].copy(), **({"q_dm_i8": zc["q_dm_i8"].copy(), "q_dp_i8": zc["q_dp_i8"].copy()} if ("q_dm_i8" in zc.files and "q_dp_i8" in zc.files) else {}), **({"q_dm_raw_i8": zc["q_dm_raw_i8"].copy(), "q_dp_raw_i8": zc["q_dp_raw_i8"].copy()} if ("q_dm_raw_i8" in zc.files and "q_dp_raw_i8" in zc.files) else {})}
                                    else:
                                        q3_c = qd0["q_3di"].copy(); qp_c = qd0["q_3di_prof"].copy()
                                        qaj_c = qaj0.copy(); qb_c = qb0.copy()
                                    seed_src_ci = _load_hits(_mc_seed_pfx or "h1", ci)
                                    qg_ci = None
                                    if use_gpu:
                                        qd_cur_v = {**qd0, "q_3di": q3_c, "q_3di_prof": qp_c, **({"_q_tok_p3": _qtok_cur} if _qtok_cur is not None else {})}
                                        qg_ci = _upload_q(qd_cur_v, qaj_c, qap0, qb_c)
                                    pr_ci = build_blastx_round_profiles(
                                        act_cand_mc[ci], seed_src_ci, k_work, prev_sigs_mc[ci], qd0, qaj_c,
                                        q3_c, qp_c, qb_c,
                                        idx, models, inc_ev_eff, n_iters, seed_guar_mc[ci],
                                        q_gpu=qg_ci, use_gpu=use_gpu,
                                        use_dense_prefilter=use_dense_prefilter, defer_barycenter=True,
                                        allow_lazy_runner=True, q_tok_cur=_qtok_cur,
                                    )
                                    del qg_ci, seed_src_ci
                                    if pr_ci is None:
                                        act_cand_mc[ci] = []
                                        continue
                                    ref_q_ci = pr_ci["refined_q"]
                                    qd_a = pr_ci["qdata_act"]
                                    enc_a = qd_a["q_encoded_mask"].astype(np.float32)
                                    qa_j_a = enc_a * (((_w3_mc / _cc_mc) * np.sqrt(np.clip(qd_a["q_conf"], 0.0, 1.0))).astype(np.float32) if getattr(idx, "t_conf_packed", False) else np.full(len(qd_a["q_aa"]), _w3_mc, dtype=np.float32))
                                    qa_p_a = enc_a * (_w3_mc * np.sqrt(np.clip(qd_a["q_conf"], 0.0, 1.0))).astype(np.float32)
                                    qb_a = enc_a * compute_3di_comp_bias_cpu(qd_a["s_offsets"], qd_a["q_aa"], qd_a["q_3di"], MAT3DI_NATS, q_stride=3, q_3di_prof_flat=qd_a.get("q_3di_prof"))
                                    if _it < n_iters:
                                        for ai_u, qi_u in enumerate(ref_q_ci):
                                            for sb in (0, 1):
                                                os0, os1 = int(qd0["s_offsets"][(qi_u << 1) | sb]), int(qd0["s_offsets"][((qi_u << 1) | sb) + 1])
                                                as0, as1 = int(qd_a["s_offsets"][(ai_u << 1) | sb]), int(qd_a["s_offsets"][((ai_u << 1) | sb) + 1])
                                                q3_c[os0:os1] = qd_a["q_3di"][as0:as1]
                                                qp_c[os0:os1] = qd_a["q_3di_prof"][as0:as1]
                                                qb_c[os0:os1] = qb_a[as0:as1]
                                                qaj_c[os0:os1] = qa_j_a[as0:as1]
                                        _save_kw = dict(q_3di=q3_c, q_3di_prof=qp_c, q_alpha_joint=qaj_c, q_bias=qb_c)
                                        _qtok_a = qd_a.get("_q_tok_p3")
                                        if _qtok_cur is not None and _qtok_a is not None:
                                            qz_c = _qtok_cur["q_z_i8"].copy()
                                            qph_c = _qtok_cur["q_phi_u8"].copy()
                                            qtb_c = _qtok_cur["q_tok_bias_u8"].copy()
                                            qdm_c = _qtok_cur["q_dm_i8"].copy() if "q_dm_i8" in _qtok_cur else None
                                            qdp_c = _qtok_cur["q_dp_i8"].copy() if "q_dp_i8" in _qtok_cur else None
                                            qdmr_c = _qtok_cur["q_dm_raw_i8"].copy() if "q_dm_raw_i8" in _qtok_cur else None
                                            qdpr_c = _qtok_cur["q_dp_raw_i8"].copy() if "q_dp_raw_i8" in _qtok_cur else None
                                            for ai_u, qi_u in enumerate(ref_q_ci):
                                                for sb in (0, 1):
                                                    os0, os1 = int(qd0["s_offsets"][(qi_u << 1) | sb]), int(qd0["s_offsets"][((qi_u << 1) | sb) + 1])
                                                    as0, as1 = int(qd_a["s_offsets"][(ai_u << 1) | sb]), int(qd_a["s_offsets"][((ai_u << 1) | sb) + 1])
                                                    qz_c[os0:os1] = _qtok_a["q_z_i8"][as0:as1]
                                                    qph_c[os0:os1] = _qtok_a["q_phi_u8"][as0:as1]
                                                    qtb_c[os0:os1] = _qtok_a["q_tok_bias_u8"][as0:as1]
                                                    if qdm_c is not None and qdp_c is not None and "q_dm_i8" in _qtok_a:
                                                        qdm_c[os0:os1] = _qtok_a["q_dm_i8"][as0:as1]
                                                        qdp_c[os0:os1] = _qtok_a["q_dp_i8"][as0:as1]
                                                    if qdmr_c is not None and qdpr_c is not None and "q_dm_raw_i8" in _qtok_a:
                                                        qdmr_c[os0:os1] = _qtok_a["q_dm_raw_i8"][as0:as1]
                                                        qdpr_c[os0:os1] = _qtok_a["q_dp_raw_i8"][as0:as1]
                                            _save_kw.update(q_z_i8=qz_c, q_phi_u8=qph_c, q_tok_bias_u8=qtb_c)
                                            if qdm_c is not None and qdp_c is not None:
                                                _save_kw.update(q_dm_i8=qdm_c, q_dp_i8=qdp_c, **({"q_dm_raw_i8": qdmr_c, "q_dp_raw_i8": qdpr_c} if qdmr_c is not None and qdpr_c is not None else {}))
                                        np.savez(qcur_p, **_save_kw)
                                    sd_a = {
                                        "q_nt_lens": qd_a["q_nt_lens"], "s_lens": qd_a["s_lens"],
                                        "s_offsets": qd_a["s_offsets"], "q_aa": qd_a["q_aa"],
                                        "q_3di": qd_a["q_3di"], "q_conf": qd_a["q_conf"],
                                        "q_encoded_mask": qd_a["q_encoded_mask"],
                                        "q_alpha_joint": qa_j_a, "q_alpha_pref": qa_p_a,
                                        "q_bias": qb_a, "win_q_idx": qd_a["win_q_idx"],
                                        "win_q_off": qd_a["win_q_off"], "win_q_len": qd_a["win_q_len"],
                                        "win_pooled": qd_a["win_pooled"], "win_frame_conf": qd_a["win_frame_conf"],
                                        **({"win_mid_pooled": qd_a["win_mid_pooled"]} if qd_a.get("win_mid_pooled") is not None else {}),
                                        **({"win_fold_nt_len": qd_a["win_fold_nt_len"]} if qd_a.get("win_fold_nt_len") is not None else {}),
                                        **({"_prewhitened_3f_top": qd_a["_prewhitened_3f_top"]} if qd_a.get("_prewhitened_3f_top") is not None else {}),
                                        **({"_prewhitened_3f_mid": qd_a["_prewhitened_3f_mid"]} if qd_a.get("_prewhitened_3f_mid") is not None else {}),
                                        "q_3di_prof": qd_a["q_3di_prof"],
                                        **({"q_z_i8": qd_a["_q_tok_p3"]["q_z_i8"], "q_phi_u8": qd_a["_q_tok_p3"]["q_phi_u8"], "q_tok_bias_u8": qd_a["_q_tok_p3"]["q_tok_bias_u8"], **({"q_dm_i8": qd_a["_q_tok_p3"]["q_dm_i8"], "q_dp_i8": qd_a["_q_tok_p3"]["q_dp_i8"]} if "q_dm_i8" in qd_a["_q_tok_p3"] else {}), **({"q_dm_raw_i8": qd_a["_q_tok_p3"]["q_dm_raw_i8"], "q_dp_raw_i8": qd_a["_q_tok_p3"]["q_dp_raw_i8"]} if "q_dm_raw_i8" in qd_a["_q_tok_p3"] else {})} if qd_a.get("_q_tok_p3") is not None else {}),
                                    }
                                    cached[pfx, ci] = QueryColumns(td / f"{pfx}_{ci}.dat", sd_a)
                                    (td / f"n_{pfx}_{ci:06d}.json").write_text(json.dumps(qd_a["q_names"]))
                                    active_chunks.append(ci)
                                    pr_meta_by_ci[ci] = (ref_q_ci, pr_ci["loci_by_ai"], pr_ci["self_digs_by_ai"])
                                    # Spill any pre-populated prev_surv & skip_keys for this chunk directly to td/ (O(1) host RAM!).
                                    _ps_init = pr_ci["prev_surv_by_bi"]
                                    if any(_ps_init.values()):
                                        _bl0, _nl0, _tl0, _wl0 = [], [], [], []
                                        for _bi0, _lst0 in _ps_init.items():
                                            for _x0 in _lst0:
                                                _bl0.append(_bi0); _nl0.append(_x0[0]); _tl0.append(_x0[1]); _wl0.append(_x0[2])
                                        np.savez(
                                            td / f"bary_{pfx}_{ci:06d}.npz",
                                            bi=np.asarray(_bl0, dtype=np.int32), nsi=np.asarray(_nl0, dtype=np.int32),
                                            ti=np.asarray(_tl0, dtype=np.int32), wo=np.asarray(_wl0, dtype=np.int32),
                                        )
                                    for _bi_sk, _arr_sk in pr_ci.get("skip_keys_by_bi", {}).items():
                                        if _arr_sk is not None and len(_arr_sk) > 0:
                                            np.save(td / f"sk_{pfx}_{_bi_sk:04d}_{ci:06d}.npy", _arr_sk)
                                    if pr_ci.get("bary_seeds"):
                                        if mc_blk_digs is None:
                                            mc_blk_digs = pr_ci.get("blk_digs")
                                        for _sl_c, _ow_c in zip(pr_ci["bary_seeds"], pr_ci["bary_wins"]):
                                            mc_bary_seeds.append(_sl_c)
                                            mc_bary_meta.append((ci, _ow_c))
                                            if len(mc_bary_seeds) >= _MC_BARY_WAVE_LOCI:
                                                _flush_mc_bary_wave()
                                    act_cand_mc[ci] = ref_q_ci
                                if own_model and _it == n_iters and models.runner is not None:
                                    models.runner = None
                                    if use_gpu:
                                        xp.cuda.empty_cache()
                                if not active_chunks:
                                    break
                                _flush_mc_bary_wave()
                                _run_block_outer_pass(pfx, active_chunks, hpfx, prev_by_ci_bi="disk", pass2_joint_only=True, skip_by_ci_bi="disk")

                        # Stream the final merge in query order, including chunks
                        # without a single active query (or any hits at all).
                        for ci in range(n_chunks):
                            first = _load_hits("h1", ci)
                            _dna_ci = json.loads((td / f"dna_{ci:06d}.json").read_text()) if want_a3m else None
                            def _ld_p1(_ci=ci):
                                _qd, _qaj, _, _qaz, _qbi = _load_chunk_npz("q", _ci)
                                return (_qd, _qaj, _qaz, _qbi)
                            if ci in pr_meta_by_ci:
                                ref_q_ci, loci_ci, sdigs_ci = pr_meta_by_ci.pop(ci)
                                refined = _load_hits(hpfx, ci, pfx)
                                def _ld_p2(_ci=ci, _p=pfx):
                                    _qd, _qaj, _, _qaz, _qbi = _load_chunk_npz(_p, _ci)
                                    return (_qd, _qaj, _qaz, _qbi)
                                _emit_chunk(
                                    _merge_terminal(first, refined, ref_q_ci, dict(loci_by_ai=loci_ci, self_digs_by_ai=sdigs_ci)),
                                    p1_ctx=(_ld_p1 if need_bx_extra else None),
                                    p2_ctx=(_ld_p2 if need_bx_extra else None),
                                    raw_dna_seqs=_dna_ci,
                                )
                                del refined
                            else:
                                _emit_chunk(
                                    first,
                                    p1_ctx=(_ld_p1 if need_bx_extra else None),
                                    p2_ctx=None,
                                    raw_dna_seqs=_dna_ci,
                                )
                            del first
    finally:
        if a3m_writer is not None:
            a3m_writer.close()
            if keep_lines_in_mem:
                out_lines.extend(a3m_writer.blocks_mem)
        if out_fh is not None and close_out:
            out_fh.close()

    t_tot = time.perf_counter() - t0
    stats = {
        "n_queries": n_queries_total, "n_targets": idx.n_targets, "n_blocks": n_files,
        "n_windows": n_windows_total, "n_dp_pairs": t_accum["n_dp_pairs"],
        "n_nom_survivors": t_accum["n_nom_survivors"], "n_hits": n_hits_written,
        "t_encode_s": round(t_accum["t_encode_s"], 3),
        "t_prefilter_s": round(t_accum["t_prefilter_s"], 3),
        "t_align_s": round(t_accum["t_align_s"], 3),
        "t_evalue_s": round(t_accum["t_evalue_s"], 3),
        "t_total_s": round(t_tot, 3),
        "q_per_s": round(n_queries_total / max(1e-6, t_tot), 2),
    }
    if not quiet:
        print(
            f"[parallax] {n_queries_total:,}q x {idx.n_targets:,}t ({n_files} blk) -> {n_hits_written:,} hits in {t_tot:.2f}s "
            f"({stats['q_per_s']:.1f} q/s | enc {t_accum['t_encode_s']:.1f}s, pref {t_accum['t_prefilter_s']:.1f}s, "
            f"dp {t_accum['t_align_s']:.1f}s, ev {t_accum['t_evalue_s']:.1f}s)",
            file=(sys.stderr if str(out_tsv) == "-" else sys.stdout),
            flush=True,
        )
    if return_stats:
        return out_lines, stats
    return out_lines


def calibrate_alp(
    val_proteins_fasta: str | Path,
    target_index: str | Path | ParallaxIndex | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    n_targets_sample: int = 500,
    seed: int = 4242,
    genetic_code: int = 1,
    save_to_model_dir: bool = False,
) -> dict:
    """Homolog-free two-distribution EVD calibration for blastx (6-frame) and blastp (stride-1).

    Matches the exact runtime Layer-1 (Bartlett tau_LR), Layer-2 (pairwise Yu-Altschul and
    Product-MGF lambda scaling), and Layer-3 (per-hit reflected-window rev(T) subtraction)
    pipeline without trimming null tails:
      - Evolutionary channel: reversed queries (multi-length across 1 window for blastx, full
        proteins for blastp) scored against real targets via the sparse prefilter when the
        database exceeds SPARSE_TOP_K (exact all-pairs otherwise).
      - Joint channel: forward queries scored against a strictly disjoint split of reversed,
        freshly encoded targets (exact all-pairs) so neural 3Di polarity on reversed symmetric
        folds is reflected without forward homolog contamination. Note that pairwise Layer-3
        reverse-target MLE draws random reversed-orientation pairs (rev(Q) vs rev(T) or
        disjoint Q vs T) rather than a separate third sequence pool.
    """
    models = ParallaxModels(model_dir=model_dir, device=device, quiet=True, _require_scoring_version=False)
    recs = [(nm, seq.strip().upper()) for nm, seq in read_sequences(val_proteins_fasta) if len(seq.strip()) >= 50]
    rng = np.random.default_rng(seed)
    if len(recs) < 4:
        raise ValueError(f"calibrate_alp requires at least 4 proteins >= 50 AA, got {len(recs)}")

    codon_tbl = get_codon_table(genetic_code)
    aa_to_codons: list[list[str]] = [[] for _ in range(20)]
    bases = "ACGT"
    for c_idx in range(64):
        aa = int(codon_tbl[c_idx])
        if aa < 20:
            aa_to_codons[aa].append(bases[c_idx >> 4] + bases[(c_idx >> 2) & 3] + bases[c_idx & 3])

    def _back_translate(ps: str) -> str:
        return "".join(
            aa_to_codons[i][int(rng.integers(len(aa_to_codons[i])))]
            for ch in ps if (i := AA_ALPHABET.find(ch)) >= 0 and aa_to_codons[i]
        )

    perm = rng.permutation(len(recs))
    max_q_aa = WINDOW_SIZE_NT // 3
    strata_aa = (50, max(51, max_q_aa // 3), max(52, max_q_aa // 2), max_q_aa)
    aa_bg_f64 = AA_BG_PROBS.astype(np.float64)

    xp = backend(models.device)
    use_gpu = str(models.device).startswith("cuda") and xp.cuda.is_available() and (_CUDA_LIB is not None)
    dev = xp.device(models.device if use_gpu else "cpu")
    if use_gpu:
        xp.cuda.set_device(dev.index if dev.index is not None else xp.cuda.current_device())

    # Derive encoder structural weight w_3di strictly from unlabeled calibration sequences via
    # Karlin-Altschul relative entropy: w_3di = H_3di(encoder) / (H_3di(encoder) + H_BLOSUM62_KL).
    _w_sub = [protein_to_aa_idx(recs[vi][1][:512]) for vi in perm[: min(500, len(perm))]]
    _ws3, _, _wcf, _, _, _wprof = (models.acquire_runner() if hasattr(models, 'acquire_runner') else models.runner).encode_aa_list(_w_sub, need_pssm=False, need_pooled=False, need_3di_prof=True)
    derived_c_cal = round(float(np.concatenate(_wcf).mean()), 4)
    _cal_rvq_lut = rvq_conf_scale_lut(derived_c_cal, True)
    set_rvq_conf_lut(_cal_rvq_lut, device=dev if use_gpu else None)
    set_mgf_rvq_conf_lut(_cal_rvq_lut)
    _ws3_f = np.concatenate(_ws3)
    _wprof_f = np.concatenate(_wprof, axis=0).astype(np.float64) * (1.0 / PROF_3DI_SCALE)
    _wc3 = np.bincount(_ws3_f, minlength=20)[:20].astype(np.float64)
    _wbg3 = _wc3 / max(1.0, float(_wc3.sum()))
    _lo, _hi = 0.05, 5.0
    for _ in range(40):
        _mid = 0.5 * (_lo + _hi)
        if float((np.exp(np.minimum(25.0, _mid * _wprof_f)) @ _wbg3).mean()) > 1.0:
            _hi = _mid
        else:
            _lo = _mid
    _lam_3di_ka = 0.5 * (_lo + _hi)
    _H_3di_ka = max(0.0, float(_lam_3di_ka * (_wprof_f[np.arange(len(_ws3_f)), _ws3_f] - (_wprof_f @ _wbg3)).mean()))
    derived_w_3di = round(float(_H_3di_ka / max(1e-9, _H_3di_ka + BLOSUM62_KL_NATS)), 4)

    def _encode_q_batch(q_recs: list[tuple[str, str]], is_prot: bool) -> dict:
        Nq = len(q_recs)
        if not is_prot:
            qd = _encode_queries(q_recs, models, genetic_code=genetic_code, need_3di_prof=True, need_pooled=False)
            qa_j = ((derived_w_3di / max(0.1, derived_c_cal)) * np.sqrt(np.clip(qd["q_conf"], 0.0, 1.0))).astype(np.float32)
            qb = compute_3di_comp_bias_cpu(qd["s_offsets"], qd["q_aa"], qd["q_3di"], MAT3DI_NATS, q_stride=3, q_3di_prof_flat=qd.get("q_3di_prof"))
            out = {
                "Nq": Nq, "ns": 2, "q_step": 3,
                "s_offsets": qd["s_offsets"], "s_lens": qd["s_lens"],
                "q_lens": qd["q_nt_lens"].astype(np.float64),
                "q_aa": qd["q_aa"], "q_3di": qd["q_3di"],
                "q_alpha": qa_j, "q_alpha_pref": (derived_w_3di * np.sqrt(np.clip(qd["q_conf"], 0.0, 1.0))).astype(np.float32), "q_bias": qb, "q_3di_prof": qd.get("q_3di_prof"),
                "win_q_idx": qd["win_q_idx"], "win_q_off": qd["win_q_off"], "win_q_len": qd["win_q_len"],
            }
        else:
            aa_l = [protein_to_aa_idx(seq) for _, seq in q_recs]
            s_lens = np.array([len(a) for a in aa_l], dtype=np.int32)
            s_off = np.zeros(Nq + 1, dtype=np.int64); np.cumsum(s_lens, out=s_off[1:])
            q_aa = np.concatenate(aa_l)
            s3_t1, _, cf_l, _, _, prof_l = (models.acquire_runner() if hasattr(models, 'acquire_runner') else models.runner).encode_aa_list(aa_l, need_pssm=False, need_pooled=False, need_3di_prof=True)
            q_3di = np.concatenate(s3_t1)
            q_prof = np.ascontiguousarray(np.concatenate(prof_l, axis=0), dtype=np.int8) if prof_l else None
            qa_j = ((derived_w_3di / max(0.1, derived_c_cal)) * np.sqrt(np.clip(np.concatenate(cf_l), 0.0, 1.0))).astype(np.float32)
            qb = compute_3di_comp_bias_cpu(s_off, q_aa, q_3di, MAT3DI_NATS, q_stride=1, q_3di_prof_flat=q_prof)
            out = {
                "Nq": Nq, "ns": 1, "q_step": 1,
                "s_offsets": s_off, "s_lens": s_lens,
                "q_lens": s_lens.astype(np.float64),
                "q_aa": q_aa, "q_3di": q_3di,
                "q_alpha": qa_j, "q_alpha_pref": (derived_w_3di * np.sqrt(np.clip(np.concatenate(cf_l), 0.0, 1.0))).astype(np.float32), "q_bias": qb, "q_3di_prof": q_prof,
                "win_q_idx": np.arange(Nq, dtype=np.int32),
                "win_q_off": np.zeros(Nq, dtype=np.int32),
                "win_q_len": s_lens.copy(),
            }
        if use_gpu:
            qg = {
                "s_offsets": to_device(out["s_offsets"], dev),
                "q_aa": to_device(out["q_aa"], dev),
                "q_3di": to_device(out["q_3di"], dev),
                "q_alpha": to_device(out["q_alpha"], dev),
                "q_alpha_pref": to_device(out["q_alpha_pref"], dev),
                "q_bias": to_device(out["q_bias"], dev),
            }
            if out["q_3di_prof"] is not None:
                qg["q_3di_prof"] = to_device(out["q_3di_prof"], dev)
            out["q_gpu"] = qg
        else:
            out["q_gpu"] = None
        return out

    def _score_dp(qb_d: dict, ha_d: dict, t_gpu_d: dict | None, pq, pt, po, pl, rev_t: bool):
        qs = qb_d["q_step"]
        fs_e = 500.0 if qs == 1 else CALIBRATED_FS
        fs_j = 500.0 if qs == 1 else CALIBRATED_FS_J
        sp_u = -500.0 if qs == 1 else CALIBRATED_STOP_PEN
        if use_gpu and t_gpu_d is not None and qb_d["q_gpu"] is not None:
            cpu_a = {
                "q_offsets": qb_d["s_offsets"], "q_aa": qb_d["q_aa"], "q_3di": qb_d["q_3di"],
                "q_alpha": qb_d["q_alpha"], "q_bias": qb_d["q_bias"], "q_3di_prof": qb_d["q_3di_prof"],
                "t_offsets": ha_d["t_offsets"], "t_aa": ha_d["t_aa"], "t_3di": ha_d["t_3di"],
                "t_rvq": ha_d["t_rvq"], "t_bias": ha_d["t_bias"],
            }
            return fsw3_dual_score_batch_cuda(
                pq, pt, po, pl, qb_d["q_gpu"], t_gpu_d, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                CALIBRATED_GO, CALIBRATED_GE, fs_e, sp_u, rev_t, True,
                q_stride=qs, cpu_arrays=cpu_a,
                go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=fs_j,
            )
        return fsw3_dual_score_batch_cpu(
            pq, pt, po, pl, qb_d["s_offsets"], qb_d["q_aa"], qb_d["q_3di"], qb_d["q_alpha"], qb_d["q_bias"],
            ha_d["t_offsets"], ha_d["t_aa"], ha_d["t_3di"], ha_d["t_rvq"], ha_d["t_bias"],
            models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            CALIBRATED_GO, CALIBRATED_GE, fs_e, sp_u, rev_t, True,
            q_stride=qs, q_3di_prof_flat=qb_d["q_3di_prof"],
            go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=fs_j,
        )

    def _topk_per_query(qi: np.ndarray, scores: np.ndarray, k_keep: int) -> np.ndarray:
        if len(qi) == 0:
            return np.empty(0, dtype=np.int64)
        oi = np.lexsort((-scores, qi))
        qs_a = qi[oi]
        starts = np.nonzero(np.concatenate([[True], qs_a[1:] != qs_a[:-1]]))[0]
        ends = np.concatenate([starts[1:], [len(oi)]])
        chunks = [oi[a : min(b, a + k_keep)] for a, b in zip(starts, ends)]
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)

    def _fast_mu_rev(cal: EValueCalibrator, wl: np.ndarray, tl: np.ndarray, is_prot: bool) -> np.ndarray:
        wt = wl.astype(np.int64) * 1_000_000 + tl.astype(np.int64)
        uwt, iwt = np.unique(wt, return_inverse=True)
        mu_u = np.array(
            [cal.expected_null_median(float(x // 1_000_000), float(x % 1_000_000), is_protein=is_prot) for x in uwt],
            dtype=np.float32,
        )
        return mu_u[iwt]

    def _reflected_rev(qb_d: dict, ha_d: dict, t_gpu_d: dict | None, spq, spt, spo, spl, is_prot: bool):
        re1, rj1 = _score_dp(qb_d, ha_d, t_gpu_d, spq, spt, spo, spl, True)
        if is_prot:
            return re1, rj1
        opp = spq ^ 1
        sLo = qb_d["s_lens"][opp]
        opo = np.maximum(0, sLo - spo - spl).astype(np.int32)
        opl = np.minimum(spl, np.maximum(0, sLo - opo)).astype(np.int32)
        re2, rj2 = _score_dp(qb_d, ha_d, t_gpu_d, opp, spt, opo, opl, True)
        return np.maximum(re1, re2), np.maximum(rj1, rj2)

    def _fit_channel(
        qb_d: dict, ha_d: dict, t_gpu_d: dict | None, n_targets_db: int, db_tot_aa: int,
        bg3_use: np.ndarray, h_ent: float, is_prot: bool, is_joint: bool,
        csr_cpu: dict | None = None, csr_gpu: dict | None = None,
    ) -> dict:
        Nq = qb_d["Nq"]; ns = qb_d["ns"]; qs = qb_d["q_step"]
        # 1. Unbiased pairwise Layer-3 null MLE on random target sample
        k_rev = min(max(1, n_targets_sample), n_targets_db)
        ts_r = rng.choice(n_targets_db, k_rev, replace=False).astype(np.int32)
        t_lr = (ha_d["t_offsets"][ts_r + 1] - ha_d["t_offsets"][ts_r]).astype(np.float64)
        nq_r = min(Nq, 400)
        pqr = np.repeat(np.arange(ns * nq_r, dtype=np.int32), k_rev)
        ptr = np.tile(ts_r, ns * nq_r)
        por = np.zeros(len(pqr), dtype=np.int32)
        plr = qb_d["s_lens"][pqr].astype(np.int32)
        rer, rjr = _score_dp(qb_d, ha_d, t_gpu_d, pqr, ptr, por, plr, True)
        rr = rjr if is_joint else rer
        rr_2d = rr.reshape(nq_r, ns, k_rev).max(axis=1)
        win_lr = qb_d["s_lens"][::ns][:nq_r].astype(np.float64)
        cal = EValueCalibrator(0.35 if is_joint else 0.85, 1e-4 if is_joint else 0.05, CALIBRATED_FS_J if is_joint else CALIBRATED_FS, h_ent)
        cal.fit_rev_pairwise_mle(rr_2d, win_lr, t_lr, is_protein=is_prot)

        # 2. Candidate generation matching runtime prefilter (or exact all-pairs for compact DBs)
        if csr_cpu is not None and n_targets_db > SPARSE_TOP_K:
            wq_i, wq_o, wq_l = qb_d["win_q_idx"], qb_d["win_q_off"], qb_d["win_q_len"]
            cand_t, _ = _block_prefilter(
                blk_evo, models, (wq_i, wq_o, wq_l),
                (qb_d['s_offsets'], qb_d['q_aa'], qb_d['q_3di'], qb_d['q_alpha_pref'], qb_d['q_bias']),
                SPARSE_TOP_K, True, True, qs, csr_gpu, qb_d['q_gpu'], t_gpu_d,
                host=prefilter_unified_fast, targets=ha_d,
            )
            vm = cand_t >= 0
            wi, _ = np.nonzero(vm)
            pq = wq_i[wi].astype(np.int32); pt = cand_t[vm].astype(np.int32)
            po = wq_o[wi].astype(np.int32); pl = wq_l[wi].astype(np.int32)
        else:
            Ns = ns * Nq
            pq = np.repeat(np.arange(Ns, dtype=np.int32), n_targets_db)
            pt = np.tile(np.arange(n_targets_db, dtype=np.int32), Ns)
            po = np.zeros(len(pq), dtype=np.int32)
            pl = qb_d["s_lens"][pq].astype(np.int32)

        # 3. Exact forward DP + runtime L1/L2/L3 evaluation on top-64 raw pairs per query
        se, sj = _score_dp(qb_d, ha_d, t_gpu_d, pq, pt, po, pl, False)
        sc_raw = sj if is_joint else se
        qi = pq if is_prot else (pq >> 1)
        ks = _topk_per_query(qi, sc_raw, 64)
        z_k = np.empty(0, dtype=np.float64); stl = np.empty(0, dtype=np.int32)
        if len(ks) > 0:
            spq, spt, spo, spl = pq[ks], pt[ks], po[ks], pl[ks]
            stau = compute_tau_pairs_cpu(spq, spo, spl, qb_d["s_offsets"], qb_d["q_aa"], is_prot)
            inv_sq = 1.0 / np.sqrt(np.maximum(1.0, stau))
            syr = solve_yu_altschul_batch_fast(
                spq, spt, spo, spl, qb_d["s_offsets"], qb_d["q_aa"],
                ha_d["t_offsets"], ha_d["t_aa"], ha_d["t_rvq"], models.rvq_cb,
                BLOSUM62_NATS, models.aa_bg, 1.0, is_prot, t_3di_flat=ha_d["t_3di"],
            )
            if is_joint:
                sy3 = solve_joint_product_mgf_ya_fast(
                    spq, spt, spo, spl, qb_d["s_offsets"], qb_d["q_aa"], qb_d["q_3di"],
                    qb_d["q_alpha"], qb_d["q_bias"], ha_d["t_offsets"], ha_d["t_aa"],
                    ha_d["t_3di"], ha_d["t_bias"], BLOSUM62_NATS, MAT3DI_NATS, aa_bg_f64, bg3_use, is_prot,
                    q_3di_prof_flat=qb_d.get("q_3di_prof"), t_rvq_flat=ha_d["t_rvq"], rvq_cb=models.rvq_cb, w_3di=derived_w_3di,
                )
                eff_r = sy3 * inv_sq
            else:
                eff_r = syr * inv_sq
            sre, srj = _reflected_rev(qb_d, ha_d, t_gpu_d, spq, spt, spo, spl, is_prot)
            srev = srj if is_joint else sre
            stl = (ha_d["t_offsets"][spt + 1] - ha_d["t_offsets"][spt]).astype(np.int32)
            mu_r = _fast_mu_rev(cal, spl, stl, is_prot)
            z_k = eff_r * np.maximum(0.0, sc_raw[ks] - np.maximum(0.0, srev - mu_r))

        cal.fit_from_null_pairs_per_target(Nq, qi[ks], z_k, stl, qb_d["q_lens"], int(db_tot_aa), int(n_targets_db), is_protein=is_prot)
        return cal.to_dict()

    # Build evolutionary target database (real proteins; reversed queries guarantee zero homologs)
    owned_idx = False
    blk_evo = None
    if target_index is not None:
        owned_idx = not isinstance(target_index, ParallaxIndex)
        idx_cal = target_index if not owned_idx else ParallaxIndex(target_index)
        blk_evo = idx_cal.blocks[0]
        ha_evo = blk_evo._target_views()
        n_t_evo = int(blk_evo.n_targets)
        aa_evo = int(blk_evo.total_aa)
        bg3_cal = derive_3di_ka_equilibrium(MAT3DI_NATS)[0]
        t_gpu_evo = blk_evo.get_gpu_dp(dev, models=models) if use_gpu else None
        csr_gpu_evo = blk_evo.get_gpu_csr(dev, models=models) if (use_gpu and n_t_evo > SPARSE_TOP_K) else None
        csr_evo = (
            {k: csr_gpu_evo[k] for k in ("max_df", "w_m11", "n_m11_keys", "w_3di", "n_3di_keys")}
            if csr_gpu_evo is not None
            else (blk_evo.get_transient_csr() if n_t_evo > SPARSE_TOP_K else None)
        )
        evo_q_pool = perm
    else:
        n_split_e = min(max(1, n_targets_sample), len(perm) // 2)
        t_recs_e = [recs[i] for i in perm[:n_split_e]]
        _, te_off, te_aa, te_3di, te_rvq, te_bias, _ = _encode_target_block(t_recs_e, models)
        ha_evo = {"t_offsets": te_off, "t_aa": te_aa, "t_3di": te_3di, "t_rvq": te_rvq, "t_bias": te_bias}
        n_t_evo = n_split_e
        aa_evo = int(te_off[-1])
        bg3_cal = derive_3di_ka_equilibrium(MAT3DI_NATS)[0]
        t_gpu_evo = None if not use_gpu else {
            "t_offsets": to_device(te_off, dev), "t_aa": to_device(te_aa, dev),
            "t_3di": to_device(te_3di, dev), "t_rvq": to_device(te_rvq.view(np.int16), dev),
            "t_bias": to_device(te_bias, dev),
        }
        csr_evo = None; csr_gpu_evo = None
        evo_q_pool = perm[n_split_e:]

    h_jnt = _compute_analytical_joint_entropy(derived_w_3di, bg3=bg3_cal)

    # Reversed multi-length DNA queries & full reversed protein queries for evolutionary channel
    dna_rev: list[tuple[str, str]] = []
    prot_rev: list[tuple[str, str]] = []
    for vi in evo_q_pool:
        nm, s = recs[vi]
        if len(prot_rev) < 2000:
            prot_rev.append((nm, s[::-1][:512]))
        if len(dna_rev) < 2000:
            tl = strata_aa[len(dna_rev) % len(strata_aa)]
            if len(s) >= tl:
                dna_rev.append((nm, _back_translate(s[:tl][::-1])))
    if len(dna_rev) < 64:
        dna_rev = [(recs[vi][0], _back_translate(recs[vi][1][:max_q_aa][::-1])) for vi in evo_q_pool]

    # Disjoint split of reversed freshly encoded targets + forward full-window queries for joint channel
    half = len(perm) // 2
    n_t_jnt_req = min(max(n_targets_sample, 1000), half)
    t_recs_j = [(f"r{k}", recs[vi][1][::-1]) for k, vi in enumerate(perm[:n_t_jnt_req])]
    _, tj_off, tj_aa, tj_3di, tj_rvq, tj_bias, _ = _encode_target_block(t_recs_j, models)
    ha_jnt = {"t_offsets": tj_off, "t_aa": tj_aa, "t_3di": tj_3di, "t_rvq": tj_rvq, "t_bias": tj_bias}
    n_t_jnt = len(t_recs_j)
    aa_jnt = int(tj_off[-1])
    t_gpu_jnt = None if not use_gpu else {
        "t_offsets": to_device(tj_off, dev), "t_aa": to_device(tj_aa, dev),
        "t_3di": to_device(tj_3di, dev), "t_rvq": to_device(tj_rvq.view(np.int16), dev),
        "t_bias": to_device(tj_bias, dev),
    }

    jnt_q_pool = perm[half:]
    min_jnt_aa = max_q_aa // 2
    dna_fwd = [(recs[vi][0], _back_translate(recs[vi][1][:max_q_aa])) for vi in jnt_q_pool if len(recs[vi][1]) >= min_jnt_aa][:600]
    if len(dna_fwd) < 64:
        dna_fwd = [(recs[vi][0], _back_translate(recs[vi][1][:max_q_aa])) for vi in jnt_q_pool][:600]
    prot_fwd = [(recs[vi][0], recs[vi][1][:512]) for vi in jnt_q_pool][:600]

    try:
        evo_x = _fit_channel(
            _encode_q_batch(dna_rev, False), ha_evo, t_gpu_evo, n_t_evo, aa_evo,
            bg3_cal, BLOSUM62_REL_ENTROPY_NATS, False, False, csr_evo, csr_gpu_evo,
        )
        evo_p = _fit_channel(
            _encode_q_batch(prot_rev, True), ha_evo, t_gpu_evo, n_t_evo, aa_evo,
            bg3_cal, BLOSUM62_REL_ENTROPY_NATS, True, False, csr_evo, csr_gpu_evo,
        )
        jnt_x = _fit_channel(
            _encode_q_batch(dna_fwd, False), ha_jnt, t_gpu_jnt, n_t_jnt, aa_jnt,
            bg3_cal, h_jnt, False, True,
        )
        jnt_p = _fit_channel(
            _encode_q_batch(prot_fwd, True), ha_jnt, t_gpu_jnt, n_t_jnt, aa_jnt,
            bg3_cal, h_jnt, True, True,
        )
    finally:
        if owned_idx and blk_evo is not None:
            blk_evo.release_transient()

    res = {"scoring_version": SCORING_VERSION, "w_3di_max": derived_w_3di, "c_cal": derived_c_cal, "m_eff_blastx": 2.0, "m_eff_blastp": 2.0, "evo": evo_x, "joint": jnt_x, "evo_blastp": evo_p, "joint_blastp": jnt_p}
    if save_to_model_dir:
        payload = json.dumps(res, indent=2)
        (models.model_dir / "alp_dual.json").write_text(payload)
        alp_v = models.model_dir / VERSIONED_ALP_FILENAME
        if alp_v.exists():
            alp_v.write_text(payload)
        if len(recs) >= 128:
            fit_universal_fold_calibration_end_to_end(
                val_proteins_fasta, models, seed=seed, save_npz_path=models.model_dir / UNIV_FOLD_FILENAME,
            )
    return res
