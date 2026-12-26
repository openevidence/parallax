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
import gc
import gzip
import hashlib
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
import numpy as np
import torch

from ._defaults import DEFAULT_BLOCK_AA_LIMIT, DEFAULT_CHUNK_NT
from ._checkpoint import DEFAULT_MODEL_NAME, default_cache_dir, checked_load
from ._execution import selected_arrays, _drop, missing_bias, background, _release_dp_if_vram_tight
from . import _canonical_index
from ._topk import BlockTopK
from .tables import (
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
from ._fold_manifold import (
    UNIV_FOLD_FILENAME, UniversalFoldManifold, fit_universal_fold_calibration_end_to_end,
    harmonic_upper_bound, merge_corroborated_channel,
)
from .esm3di import FastESM3DiRunner
from .prefilter import (
    choose_block_seed_params,
    count_block_seed_df,
    AA_TO_M11, N_M11_6, N_3DI_5,
    choose_block_seed_params, build_block_seed_csr, build_block_seed_csr_cuda,
    prefilter_unified_fast, prefilter_unified_cuda, _HAS_CUDA_PREF,
)
from .dp import (
    fsw3_dual_score_batch_cpu, set_rvq_conf_lut,
    _CPU_DP_IS_INT16, fsw3_dual_score_batch_cuda,
    fsw3_traceback_batch_fast, fsw3_traceback_batch_cuda, _CUDA_LIB, derive_3di_ka_equilibrium,
)
from .evalue import (
    EValueCalibrator, BLOSUM62_REL_ENTROPY_NATS, JOINT_REL_ENTROPY_NATS, _compute_analytical_joint_entropy,
    edge_corrected_area, compute_evo_prescreen_lam_need, prescreen_evo_mgf_survivors, set_mgf_rvq_conf_lut, solve_yu_altschul_batch_fast, solve_joint_product_mgf_ya_fast, solve_yu_altschul_batch_cuda, solve_joint_product_mgf_ya_cuda, _mgf_root_20x20_exact,
    clamped_exp_evalue, compute_tblastx_areas_batch_numba,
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

# Uniform tiling & retrieval constants (identical across all query lengths and DB sizes)
WINDOW_SIZE_NT = 1050
DEFAULT_STRUCTURAL_CHUNK_NT = 3_000_000
WINDOW_STEP_NT = 525
SPARSE_TOP_K = 128
MIN_UNGAPPED_SCORE = 4.2

# Standard + extended BLAST tabular column names
DEFAULT_OUTFMT_COLS = (
    "qseqid", "sseqid", "pident", "length", "mismatch", "gapopen",
    "qstart", "qend", "sstart", "send", "evalue", "bitscore",
)
SUPPORTED_OUTFMT_COLS = set(DEFAULT_OUTFMT_COLS) | {"qlen", "slen", "qcovhsp", "frames"}


def parse_outfmt(outfmt: str | list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    if outfmt is None or outfmt == "6":
        return DEFAULT_OUTFMT_COLS
    cols = tuple(outfmt.split()) if isinstance(outfmt, str) else tuple(outfmt)
    if cols and cols[0] == "6":
        cols = cols[1:]
    if not cols:
        return DEFAULT_OUTFMT_COLS
    bad = [c for c in cols if c not in SUPPORTED_OUTFMT_COLS]
    if bad:
        raise ValueError(f"Unsupported outfmt column(s): {bad}. Supported: {sorted(SUPPORTED_OUTFMT_COLS)}")
    return cols


def format_hit_line(hit: dict, cols: tuple[str, ...] = DEFAULT_OUTFMT_COLS) -> str:
    if cols is DEFAULT_OUTFMT_COLS:
        return (
            f"{hit['qseqid']}\t{hit['sseqid']}\t{hit['pident']:.2f}\t{hit['length']}\t"
            f"{hit['mismatch']}\t{hit['gapopen']}\t{hit['qstart']}\t{hit['qend']}\t"
            f"{hit['sstart']}\t{hit['send']}\t{hit['evalue']:.2e}\t{hit['bitscore']:.1f}"
        )
    vals = []
    for c in cols:
        v = hit[c]
        if c == "pident" or c == "qcovhsp":
            vals.append(f"{v:.2f}")
        elif c == "evalue":
            vals.append(f"{v:.2e}")
        elif c == "bitscore":
            vals.append(f"{v:.1f}")
        else:
            vals.append(str(v))
    return "\t".join(vals)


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
        for fn, src_p in ((VERSIONED_ALP_FILENAME, _BUNDLED_ALP_PATH), (UNIV_FOLD_FILENAME, _BUNDLED_FOLD_PATH)):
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
        urllib.request.urlretrieve(DEFAULT_MODEL_URL, tar_path)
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
    if str(path) == "-":
        return sys.stdin, False
    p = Path(path)
    if p.suffix.lower() == ".gz":
        return gzip.open(p, "rt"), True
    return open(p, "rt"), True


def _open_text_out(path: str | Path):
    if str(path) == "-":
        return sys.stdout, False
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".gz":
        return gzip.open(p, "wt"), True
    return open(p, "wt"), True


def iter_sequences(path: str | Path) -> Iterator[tuple[str, str]]:
    """Streaming O(1)-RAM reader for FASTA/FASTQ (plain, .gz, or stdin '-'). Supports multi-line FASTQ."""
    f, should_close = _open_text_in(path)
    try:
        first = ""
        for line in f:
            s = line.strip()
            if s:
                first = s
                break
        if not first:
            return
        if first.startswith("@"):
            # FASTQ (supports both 4-line and wrapped multi-line sequence/quality blocks!)
            p0 = first[1:].split(); header = p0[0] if p0 else "seq_0"; fq_idx = 1
            while True:
                seq_parts = []
                for line in f:
                    s = line.strip()
                    if s.startswith("+"):
                        break
                    seq_parts.append(s)
                seq = "".join(seq_parts)
                # Skip quality lines matching len(seq)
                q_len = 0
                for line in f:
                    q_len += len(line.strip())
                    if q_len >= len(seq):
                        break
                yield (header, seq)
                next_hdr = None
                for line in f:
                    s = line.strip()
                    if s:
                        next_hdr = s
                        break
                if next_hdr is None or not next_hdr.startswith("@"):
                    break
                pn = next_hdr[1:].split(); header = pn[0] if pn else f"seq_{fq_idx}"; fq_idx += 1
        else:
            parts0 = first[1:].split() if first.startswith(">") else []
            name = parts0[0] if parts0 else "seq_0"
            seq_idx = 1
            buf = [] if first.startswith(">") else [first]
            for line in f:
                s = line.strip()
                if not s:
                    continue
                if s.startswith(">"):
                    yield (name, "".join(buf))
                    sp = s[1:].split()
                    name = sp[0] if sp else f"seq_{seq_idx}"
                    seq_idx += 1
                    buf = []
                else:
                    buf.append(s)
            yield (name, "".join(buf))
    finally:
        if should_close:
            f.close()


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
    if device is None or device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device


class ParallaxModels:
    """Loaded PARALLAX encoder, RVQ codebooks, and two-distribution EVD calibrators (blastx + blastp)."""

    def __init__(self, model_dir: str | Path | None = None, device: str = "auto", quiet: bool = False, _require_scoring_version: bool = True):
        _explicit_model_dir = model_dir is not None
        self.model_dir = resolve_model_dir(model_dir, quiet=quiet)
        self.device = _resolve_device(device)
        digest, self.runner = checked_load(
            self.model_dir / "esm3di.pt", _sha256_file,
            lambda: FastESM3DiRunner(self.model_dir, device=self.device),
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

    def park_runner(self) -> bool:
        """Release resident CUDA encoder weights when target-slab VRAM is tight.

        Never drops non-reloadable custom/mock runners. Reloads transparently on
        the next `acquire_runner()` call with zero extra host RAM.
        """
        if self.runner is None or not getattr(self.runner, "_is_cuda", False):
            return False
        if not isinstance(self.runner, FastESM3DiRunner):
            return False
        self.runner = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True

    def acquire_runner(self):
        """Return the live encoder runner, lazily reloading it only when needed."""
        if self.runner is None:
            self.runner = FastESM3DiRunner(self.model_dir, device=self.device)
            self.hidden_size = int(self.runner.hidden_size)
        return self.runner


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
        with (block_dir / "names.txt").open() as fh:
            self.names = [key for line in fh if (key := line.strip())]

        pq_p = block_dir / "t_pq.npy"
        emb_p = block_dir / "t_emb_c.npy"
        self.t_pq = np.load(pq_p, mmap_mode="r") if pq_p.exists() else None
        self.t_emb_c = np.load(emb_p, mmap_mode="r") if (self.t_pq is None and emb_p.exists()) else None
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

    def get_host_arrays(self) -> dict:
        if self._host_contig is None:
            self._host_contig = {
                "t_offsets": np.array(self.t_offsets, dtype=np.int64, copy=True),
                "t_aa": np.array(self.t_aa, dtype=np.uint8, copy=True),
                "t_3di": np.array(self.t_3di, dtype=np.uint8, copy=True),
                "t_rvq": np.array(self.t_rvq, dtype=np.uint16, copy=True),
                "t_bias": np.array(self.t_bias, dtype=np.uint8, copy=True) if len(self.t_bias) else np.empty(0, dtype=np.uint8),
            }
        return self._host_contig

    def _target_views(self) -> dict:
        """Read-only mapped target views (public get_host_arrays() remains writable)."""
        if self._host_contig is not None:
            return self._host_contig
        return {
            "t_offsets": np.ascontiguousarray(self.t_offsets, dtype=np.int64),
            "t_aa": np.ascontiguousarray(self.t_aa, dtype=np.uint8),
            "t_3di": np.ascontiguousarray(self.t_3di, dtype=np.uint8),
            "t_rvq": np.ascontiguousarray(self.t_rvq, dtype=np.uint16),
            "t_bias": np.ascontiguousarray(self.t_bias, dtype=np.uint8),
        }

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

    def get_gpu_dp(self, device: str | torch.device, *, models=None) -> dict | None:
        """VRAM-guarded GPU DP store upload."""
        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return None
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        if self._gpu_dp is not None and self._gpu_dp_dev == dev_idx:
            return self._gpu_dp
        if self._gpu_dp_tried and self._gpu_dp_dev == dev_idx:
            return None
        self._gpu_dp_tried = True
        self._gpu_dp_dev = dev_idx
        self._gpu_dp = self._upload_store(dev, self._target_views(), models=models)
        return self._gpu_dp

    @staticmethod
    def _upload_store(device, columns, *, models=None):
        from .dp import _get_cuda_l2_sm
        dev = torch.device(device)
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        torch.cuda.set_device(dev_idx)
        need_bytes = sum(a.nbytes for a in columns.values())
        free_bytes, _ = torch.cuda.mem_get_info(dev_idx)
        if free_bytes < need_bytes + 2 * (1024 ** 3):
            torch.cuda.empty_cache()
            free_bytes, _ = torch.cuda.mem_get_info(dev_idx)
            if free_bytes < need_bytes + 2 * (1024 ** 3):
                if models is not None and hasattr(models, "park_runner") and models.park_runner():
                    free_bytes, _ = torch.cuda.mem_get_info(dev_idx)
                if free_bytes < need_bytes + 2 * (1024 ** 3):
                    return None
        budget = _get_cuda_l2_sm(dev_idx)[0]
        for attempt in range(2):
            try:
                return {
                    key: _stream.upload(a.view(np.int16) if key == "t_rvq" else a, dev, budget)
                    for key, a in columns.items()
                }
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if attempt == 0 and models is not None and hasattr(models, "park_runner") and models.park_runner():
                    continue
                return None
        return None

    def _seed_store(self, device, *, count_only=False, models=None):
        # Posting counts need no bias; neither phase needs the residue codebook.
        dev = torch.device(device)
        if not _HAS_CUDA_PREF or dev.type != "cuda" or not torch.cuda.is_available():
            return None
        keys = ("t_offsets", "t_aa", "t_3di")
        if not count_only:
            keys += ("t_bias",)
        return self._upload_store(device, {key: getattr(self, key) for key in keys}, models=models)

    def get_gpu_csr(self, device: str | torch.device, seed_params=None, ban_masks=None, *, store=None, models=None, retain=True) -> dict | None:
        """VRAM-guarded GPU CSR upload (exact same algorithm as CPU; falls back cleanly if VRAM tight)."""
        dev = torch.device(device)
        if not _HAS_CUDA_PREF or dev.type != "cuda" or not torch.cuda.is_available():
            return None
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        # Retained blocks are paid for once across a query stream. If this
        # block will not be retained, limit the posting payload to the byte
        # size of one canonical DP store (AA, state, bias, two RVQ bytes).
        reserve = 3 * (1024 ** 3)
        if self._gpu_csr is not None and self._gpu_csr_dev == dev_idx:
            pending = self._gpu_csr.get('shard_bytes', 0)
            if pending and torch.cuda.mem_get_info(dev_idx)[0] < reserve + pending:
                torch.cuda.empty_cache()
                if torch.cuda.mem_get_info(dev_idx)[0] < reserve + pending:
                    if models is not None and hasattr(models, 'park_runner'):
                        models.park_runner()
                    if torch.cuda.mem_get_info(dev_idx)[0] < reserve + pending:
                        self._gpu_csr.clear()
                        self._gpu_csr = None
            return self._gpu_csr
        if self._gpu_csr_tried and self._gpu_csr_dev == dev_idx:
            return None
        self._gpu_csr_tried = True
        self._gpu_csr_dev = dev_idx
        torch.cuda.set_device(dev_idx)
        if self._csr_cpu is None and not self.is_legacy_v1:
            t_gpu = store if store is not None else self.get_gpu_dp(dev, models=models)
            if t_gpu is not None:
                sp_use = seed_params if seed_params is not None else choose_block_seed_params(self.total_aa)
                for attempt in range(2):
                    torch.cuda.empty_cache()
                    free_bytes, _ = torch.cuda.mem_get_info(dev_idx)
                    try:
                        budget = free_bytes - reserve
                        self._gpu_csr = build_block_seed_csr_cuda(
                            t_gpu, budget, seed_params=sp_use, ban_masks=ban_masks,
                            slab_bytes=budget if retain else 5 * DEFAULT_BLOCK_AA_LIMIT,
                        )
                    except torch.cuda.OutOfMemoryError:
                        self._gpu_csr = None
                        torch.cuda.empty_cache()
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
        free_bytes, _ = torch.cuda.mem_get_info(dev_idx)
        if free_bytes < need_bytes + reserve:
            return None
        g = {key: csr[key] for key in ("w_m11", "n_m11_keys", "w_3di", "n_3di_keys", "max_df")}
        g["aa2m11"] = torch.from_numpy(np.ascontiguousarray(AA_TO_M11, dtype=np.uint8)).to(dev)
        for nm in ("m6", "m6s", "m6a", "m6b", "d5", "d5s"):
            g[f"{nm}_ind"] = torch.from_numpy(csr[f"{nm}_ind"]).to(dev)
            g[f"{nm}_t"] = torch.from_numpy(csr[f"{nm}_t"].view(np.int32)).to(dev)
            g[f"{nm}_p"] = torch.from_numpy(csr[f"{nm}_p"].view(np.int32)).to(dev)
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
        use_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
        dev = torch.device(device if use_gpu else "cpu")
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


    def dense_topk_windows(self, win_pooled: np.ndarray, top_k: int, device: str = "cuda", return_scores: bool = False):
        """Per-window dense top-K (max across 3 reading frames before top-K -> exact <=128 pairs/window!)."""
        W, _, D = win_pooled.shape
        K = min(int(top_k), self.n_targets)
        if W == 0 or K <= 0:
            e_i = np.empty((W, 0), dtype=np.int32)
            return (e_i, np.empty((W, 0), dtype=np.float32)) if return_scores else e_i
        wn = np.linalg.norm(win_pooled, axis=2)  # (W, 3)
        w_valid = wn > 1e-6
        q_c = win_pooled - self.t_emb_mean[None, None, :]
        q_c /= np.maximum(1e-8, np.linalg.norm(q_c, axis=2, keepdims=True))
        if self.t_pq is not None and self.pq_centroids is not None:
            return pq60_topk_windows_cosine(q_c, w_valid, self.t_pq, self.pq_centroids, K, device=device, return_scores=return_scores)
        # Legacy v1 float16 chunked GEMM with 3-frame max pooling
        use_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
        dev = torch.device(device if use_gpu else "cpu")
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

    @torch.no_grad()
    def dense_topk_windows_per_target(
        self,
        win_pooled_3f: np.ndarray,
        top_k_wins: int,
        device: str | torch.device = "cuda",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact query-independent transpose of `dense_topk_windows` for swapped tblastn / tblastx D2:
        for each target protein `t` in `self` (a user query), retrieves its top `min(W, top_k_wins)`
        subject genomic windows `w` by `max_{f in {0,1,2}} cos(win_pooled_3f[w, f], t_pq[t])`.
        100% invariant to other targets in `self` and to block splitting (1b == Nb).
        """
        W = int(win_pooled_3f.shape[0])
        N = int(self.n_targets)
        if W == 0 or N == 0 or top_k_wins <= 0 or self.t_pq is None or self.pq_centroids is None:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        k_eff = min(W, int(top_k_wins))
        use_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
        dev = torch.device(device if use_gpu else "cpu")

        # Prepare centered unit-norm window embeddings (W, 3, D)
        mu_raw = self.t_emb_mean.astype(np.float32) if getattr(self, 't_emb_mean', None) is not None else None
        wp = np.asarray(win_pooled_3f, dtype=np.float32)
        if mu_raw is not None and mu_raw.shape[0] == wp.shape[2]:
            wp = wp - mu_raw[None, None, :]
        wn = np.linalg.norm(wp, axis=2, keepdims=True)
        valid_f = (wn[:, :, 0] > 1e-6)
        wp = np.where(valid_f[:, :, None], wp / np.maximum(wn, 1e-8), 0.0).astype(np.float32)
        wp_t = torch.from_numpy(wp).to(dev)  # (W, 3, D)
        vf_t = torch.from_numpy(valid_f).to(dev)  # (W, 3)

        # Decode PQ targets in bounded chunks so peak VRAM stays tiny even for 100k+ queries
        cb = torch.from_numpy(self.pq_centroids.astype(np.float32)).to(dev)  # (M, K, ds)
        M, K_pq, ds = cb.shape
        tpq_all = self.t_pq  # (N, M) uint8
        t_chunk = min(N, 2048 if use_gpu else 512)
        w_chunk = min(W, 2048 if use_gpu else 512)

        out_w = np.empty((N, k_eff), dtype=np.int32)
        ar_m = torch.arange(M, device=dev).unsqueeze(0)
        for ts in range(0, N, t_chunk):
            te = min(N, ts + t_chunk)
            bt = te - ts
            codes = torch.from_numpy(np.array(tpq_all[ts:te], dtype=np.uint8, copy=True)).to(dev, dtype=torch.long)
            t_vec = cb[ar_m, codes].reshape(bt, M * ds)  # (bt, D)
            tn = torch.linalg.norm(t_vec, dim=1, keepdim=True)
            t_vec = t_vec / torch.clamp(tn, min=1e-8)

            best_s = torch.full((bt, k_eff), -1e9, dtype=torch.float32, device=dev)
            best_i = torch.full((bt, k_eff), -1, dtype=torch.int64, device=dev)
            for ws in range(0, W, w_chunk):
                we = min(W, ws + w_chunk)
                bw = we - ws
                # (bt, D) @ (D, bw*3) -> (bt, bw, 3) -> max over 3 valid frames
                sc3 = torch.matmul(t_vec, wp_t[ws:we].reshape(bw * 3, M * ds).T).reshape(bt, bw, 3)
                sc3 = sc3.masked_fill(~vf_t[ws:we].unsqueeze(0), -1e9)
                sc_w = sc3.max(dim=2).values  # (bt, bw)
                # Deterministic tie-break by smaller canonical window index (no cross-target coupling)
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

    def _clear_buffers(self):
        # Also used on fresh copies while assembling an index in a host
        # worker: never call into the CUDA allocator from that worker.
        self._csr_cpu = None
        self._release_dp()
        self._gpu_csr = None
        self._gpu_csr_tried = False
        self._host_contig = None
        self._fm_cache = None

    def release_transient(self):
        """Free transient CSR and GPU tensors (called between blocks on multi-block databases)."""
        self._clear_buffers()
        if getattr(self, "_execution", None):
            self._execution.clear()
        for key in ("t_aa", "t_3di", "t_rvq", "t_bias", "t_pq"):
            field = getattr(self, key, None)
            if field is not None:
                _drop(field)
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
        else:
            # Backward-compatible v1 single-directory index
            self.format_version = 1
            self.t_conf_packed = False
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
        self._global_ban_masks = tuple((c > max_df) for c in tot_df) if tot_df is not None else None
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


class _PooledTiles:
    """Assign compacted rows only when rounding cannot change the outcome.

    Store at most one physical tile of pending rows. Reuse cannot alter the
    reduction shape, even in the worst case where every assignment is tied.
    Each pending row returns to its original slot and matrix height before
    committing the final product. Rows absent here were verified on disk.
    """

    def __init__(self, n, d, consume, preview=None):
        self.n = n
        self.origin = 0
        self.consume = consume
        self.preview = preview
        capacity = min(n, PQ_TILE)
        self.pos = np.empty(capacity, dtype=np.int64)
        self.x = np.empty((capacity, d), dtype=np.float32)
        self.used = 0

    def push(self, ids, pooled):
        for start in range(0, len(ids), PQ_TILE):
            sl = slice(start, start + PQ_TILE)
            idx, values = ids[sl] + self.origin, pooled[sl]
            if self.preview is not None:
                pending = self.preview(idx, values)
                idx, values = idx[pending], values[pending]
            if self.used + len(idx) > len(self.x):
                self.flush()
            target = slice(self.used, self.used + len(idx))
            self.pos[target] = idx
            self.x[target] = values
            self.used += len(idx)

    def flush(self):
        if not self.used:
            return
        idx = self.pos[:self.used]
        buf = np.empty_like(self.x)
        start = 0
        while start < self.used:
            first = int(idx[start]) // PQ_TILE * PQ_TILE
            stop = min(first + PQ_TILE, self.n)
            end = int(np.searchsorted(idx, stop))
            ids = idx[start:end]
            tile = buf[:stop-first]
            tile.fill(0.)
            slots = ids - first
            tile[slots] = self.x[start:end]
            self.consume(ids, tile, slots)
            start = end
        self.used = 0


def _center_rows(x, mean):
    for i in range(0, len(x), PQ_TILE):
        tile = x[i:i + PQ_TILE]
        tile -= mean[None, :]
        tile /= np.maximum(1e-8, np.linalg.norm(tile, axis=1, keepdims=True))


def _residue_columns(directory, size, first, values):
    """Append contiguous output ranges to their final files, not to scratch."""
    for name, data in zip(("t_aa", "t_3di", "t_rvq", "t_bias"), values):
        with (directory / (name + ".npy")).open("wb" if first else "ab") as file:
            if first:
                header = np.lib.format.header_data_from_array_1_0(data)
                header["shape"] = (size,)
                np.lib.format.write_array_header_1_0(file, header)
            data.tofile(file)


def _encode_target_block(
    recs: list[tuple[str, str]], models: ParallaxModels, encode_chunk: int = 8192, _already_sorted: bool = False,
    _reuse=None, _stable=None, _tiles=None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Encode a block of protein records into compact hot DP store (5 B/res) + raw float32 embeddings when not streamed."""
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
    t_emb_raw = (np.zeros((n_t, acquire().hidden_size), dtype=np.float32)
                 if _tiles is None else None)

    dev = torch.device(models.device if (str(models.device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    aa_bg_log_t = torch.from_numpy(np.log(models.aa_bg)).to(dev)
    b62_probs_t = torch.from_numpy(models.b62_probs).to(dev)
    b62_nats_t = torch.from_numpy(BLOSUM62_NATS).to(dev)
    rvq_cb_t = torch.from_numpy(np.ascontiguousarray(models.rvq_cb, dtype=np.float32)).to(dev)

    if _reuse is not None:
        if not _already_sorted:
            raise ValueError("Partial transfer requires canonical record order")
        _reuse.transfer(encode_chunk, aa_list, t_offsets, t_aa, t_3di, t_rvq)
    if _already_sorted:
        canon_ord = np.arange(n_t, dtype=np.int64)
    else:
        canon_ord = np.array(
            sorted(range(n_t), key=lambda i: (len(aa_list[i]), hashlib.blake2b(aa_list[i].tobytes(), digest_size=8).digest())),
            dtype=np.int64,
        )
    with torch.no_grad():
        for s in range(0, n_t, encode_chunk):
            e = min(n_t, s + encode_chunk)
            idxs = canon_ord[s:e]
            if _reuse is not None:
                idxs = idxs[~_reuse.hit[s:e]]
                if not len(idxs):
                    continue
            sub_aa = [aa_list[int(i)] for i in idxs]
            s3_t1, _, conf_l, pssm_l, pooled = acquire().encode_aa_list(sub_aa, need_pssm=True, need_pooled=True)
            c_aa = []; c_ps = []; spans = []
            for ii, orig_i in enumerate(idxs):
                oi = int(orig_i)
                aa_arr = sub_aa[ii]; L = len(aa_arr)
                if L == 0:
                    continue
                ps_i = int(t_offsets[oi]); pe_i = int(t_offsets[oi + 1])
                t3_code = (1 + np.clip(np.rint(conf_l[ii] * 6.0).astype(np.int32), 0, 6)).astype(np.uint8)
                t_3di[ps_i:pe_i] = (s3_t1[ii] & np.uint8(0x1F)) | (t3_code << np.uint8(5))
                c_aa.append(aa_arr); c_ps.append(pssm_l[ii]); spans.append((ps_i, pe_i))
            if c_aa:
                # Stream the residue-wise posterior in the same physical
                # row tiles already used by the residual quantizer. The
                # codebook sequence and reduction order stay unchanged.
                if _reuse is None:
                    aa_host = np.concatenate(c_aa)
                    ps_host = np.concatenate(c_ps, axis=0)
                else:
                    # Compact the encoder inputs, not a quantizer product.
                    origin = int(t_offsets[s])
                    aa_host = t_aa[origin:t_offsets[e]]
                    ps_host = np.zeros((len(aa_host), c_ps[0].shape[1]), c_ps[0].dtype)
                    for (ps_i, pe_i), scores in zip(spans, c_ps):
                        ps_host[ps_i - origin:pe_i - origin] = scores
                rvq_sub = np.empty(len(aa_host), np.uint16)
                if _stable is not None:
                    from ._certificate import residues
                    separated = np.empty(len(aa_host), dtype=bool)
                for start in range(0, len(aa_host), RVQ_TILE):
                    region = slice(start, start + RVQ_TILE)
                    aa_c = torch.from_numpy(aa_host[region].astype(np.int64)).to(dev).clamp(max=19)
                    ps_c = torch.from_numpy(ps_host[region]).to(dev)
                    p_evo = torch.softmax(ps_c + aa_bg_log_t, dim=-1)
                    p_post = 0.5 * b62_probs_t[aa_c] + 0.5 * p_evo
                    delta_m_g = (torch.log(p_post.clamp_min(1e-5)) - aa_bg_log_t) - b62_nats_t[aa_c]
                    del aa_c, ps_c, p_evo, p_post
                    packed = encode_rvq_4x16_tensor(delta_m_g, rvq_cb_t)
                    if _stable is not None:
                        separated[region] = residues(delta_m_g, rvq_cb_t, packed).cpu().numpy()
                    rvq_sub[region] = packed.cpu().numpy()
                    del delta_m_g, packed
                del aa_host, ps_host
                if _stable is not None:
                    offsets = t_offsets[s:e+1] - t_offsets[s]
                    errors = np.r_[0, np.cumsum(~separated, dtype=np.int64)]
                    _stable[s:e] = np.diff(errors[offsets]) == 0
                    del separated, errors
                cur = 0
                for ps_i, pe_i in spans:
                    if _reuse is not None:
                        cur = ps_i - origin
                    L = pe_i - ps_i
                    t_rvq[ps_i:pe_i] = rvq_sub[cur : cur + L]
                    cur += L
                del rvq_sub
            del pssm_l, s3_t1, conf_l, c_ps, c_aa
            if _tiles is None:
                t_emb_raw[idxs] = pooled
            else:
                _tiles.push(idxs, pooled)
            del pooled
            gc.collect()

    t_bias = compute_target_3di_bias_u8(t_offsets, t_aa, t_3di, MAT3DI_NATS)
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
    if peak is None or models.runner is None:
        return fn(emb, *args, device=device, **kwargs)
    need = pq_workspace(emb.shape, m, fit=fn is fit_pq60)
    free = torch.cuda.mem_get_info(device)[0]
    spent = torch.cuda.memory_allocated(device)
    park = getattr(models, 'park_runner', None)
    if park is not None and (need > free or (own and need > max(0, peak - spent))):
        park()
    try:
        return fn(emb, *args, device=device, **kwargs)
    except torch.cuda.OutOfMemoryError:
        if park is None or not park():
            raise
    # Leave the exception scope first: its traceback can hold the failed tile.
    torch.cuda.empty_cache()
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
) -> ParallaxIndex:
    """Stream-build a block-sharded mmap PARALLAX v2 index (5 B/res + 60 B/target PQ-60, zero persistent CSR).

    When `resume=True`, completed blocks whose content fingerprint, `block_aa_limit`, and model
    SHA-256 match the current inputs can be skipped. A changed block from a compatible packed
    encoder can also lend identical records with the same matrix geometry or a
    verified unique choice of every code under float32 rounding.
    Other records are recomputed in full, in the new canonical order. An older
    index without per-block checksums is read normally but rebuilt on its first
    resume. For caller-owned encoders, model_sha256 must identify the weights.
    """
    from . import _index_reuse

    t0 = time.perf_counter()
    owns_model = models is None
    if owns_model:
        models = ParallaxModels(model_dir=model_dir, device=device, quiet=quiet)
    gpu = str(models.device).startswith('cuda') and torch.cuda.is_available()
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

    def _flush_block(bid: int, recs_ord: list[tuple[str, str]]):
        nonlocal t_emb_mean, pq_centroids, total_targets, total_aa, encode_peak, can_resume
        bdir = blocks_root / f"b{bid:04d}"
        done_p = bdir / ".done"
        fp = _block_fingerprint(recs_ord, block_aa_limit, models.model_sha256)
        previous = None
        if can_resume:
            meta, previous = _index_reuse.resume_block(
                bdir, key, _sha256_file, recs_ord, fp, lend=lend,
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
            initial_peak = torch.cuda.max_memory_allocated(models.device)
        stable = np.ones(len(recs_ord), dtype=bool) if lend else None
        def after_encode():
            nonlocal encode_peak
            if gpu:
                # A previous job's high-water mark does not imply free memory.
                current = torch.cuda.max_memory_allocated(models.device)
                observed = current if current > initial_peak else torch.cuda.memory_allocated(models.device)
                encode_peak = max(encode_peak, observed)
                net = getattr(getattr(models.runner, 'model', None), 'backbone', None)
                if hasattr(net, 'release_turbo_scratch'):
                    net.release_turbo_scratch()

        def consume(ids, tile, slots):
            after_encode()
            _center_rows(tile, t_emb_mean)
            codes = _product_stage(models, owns_model, encode_peak, tile, pq_m,
                                   encode_pq60, pq_centroids)
            t_pq[ids] = codes[slots]
            if stable is not None:
                from ._certificate import certify_pooled
                proved = np.ones(len(ids), dtype=bool)
                certify_pooled(proved, tile[slots], pq_centroids, t_pq[ids], models.device)
                stable[ids] &= proved

        def preview(ids, rows):
            # Prove the one possible winner, retaining ambiguous rows for
            # the ordinary product at their original height and position.
            from ._certificate import pooled_candidates
            x = np.array(rows, dtype=np.float32, order="C", copy=True)
            _center_rows(x, t_emb_mean)
            codes, valid = pooled_candidates(x, pq_centroids, models.device)
            t_pq[ids[valid]] = codes[valid]
            return ~valid

        if t_emb_mean is None and fixed_center is not None:
            t_emb_mean = np.array(fixed_center, dtype=np.float32, copy=True)
            np.save(t_emb_mean_p, t_emb_mean)
        if pq_centroids is None and fixed_book is not None:
            pq_centroids = np.array(fixed_book, dtype=np.float32, copy=True)
            np.save(pq_cb_p, pq_centroids)
        # Only the block used for calibration needs to retain the training
        # embeddings. Subsequent blocks use this same product tile by tile.
        t_pq = np.empty((len(recs_ord), pq_m), dtype=np.uint8)
        tiles = (_PooledTiles(len(recs_ord), d, consume, preview if stable is not None else None)
                 if t_emb_mean is not None and pq_centroids is not None else None)
        # A refresh reads the prior generation before opening any replacement
        # file. A learned calibration needs all its original training data.
        # Otherwise the final output columns stream in encoder order.
        n = len(recs_ord)
        step = n if previous is not None or tiles is None else encode_chunk
        t_offsets = np.zeros(n + 1, dtype=np.int64)
        names = []
        counts = np.zeros(20, dtype=np.int64)
        total = sum(len(seq) for _, seq in recs_ord)
        for start in range(0, max(1, n), max(1, step)):
            region = slice(start, start + step)
            if tiles is not None:
                tiles.origin = start
            group, offsets, aa, labels, codes, bias, t_emb_raw = _encode_target_block(
                recs_ord[region], models, encode_chunk, _already_sorted=True, _reuse=previous,
                _stable=None if stable is None else stable[region], _tiles=tiles,
            )
            names.extend(group)
            t_offsets[start + 1:start + len(offsets)] = t_offsets[start] + offsets[1:]
            counts += background(labels)
            _residue_columns(bdir, total, start == 0, (aa, labels, codes, bias))
            del aa, labels, codes, bias
        if t_offsets[-1] != total or len(names) != n:
            raise ValueError("Encoded record boundaries do not match the canonical input")
        if tiles is not None:
            tiles.flush()
            del tiles
        else:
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
            if stable is not None:
                stable[previous.hit] = previous.proven[previous.hit]
            del previous
        evidence = np.packbits(stable).tobytes().hex() if stable is not None else ""
        np.save(bdir / "t_offsets.npy", t_offsets)
        np.save(bdir / "t_pq.npy", t_pq)
        (bdir / "names.txt").write_text("\n".join(names) + ("\n" if names else ""))
        b_aa = int(t_offsets[-1])
        bg3_counts = counts.tolist()
        (bdir / "block_meta.json").write_text(json.dumps({
            "block_id": bid, "n_targets": len(names), "total_aa": b_aa,
            "block_aa_limit": int(block_aa_limit), "model_sha256": models.model_sha256,
            "fingerprint": fp, "t_bias_model": T_BIAS_MODEL_ID, "bg3_counts": bg3_counts,
        }, indent=2))
        done_p.write_text(_index_reuse.marker(bdir, key, _sha256_file, evidence))
        total_targets += len(names)
        total_aa += b_aa
        if not quiet:
            print(f"[parallax] Wrote block b{bid:04d}: {len(names):,} targets, {b_aa:,} AA ({time.perf_counter() - t0:.1f}s)", flush=True)
        del t_offsets, t_emb_raw, t_pq, names
        gc.collect()

    for bid, recs_ord in _canonical_index.iter_canonical_target_blocks(
        target_fasta, block_aa_limit, iter_sequences,
    ):
        _flush_block(bid, recs_ord)
        block_id = bid + 1

    # Remove stale higher-numbered blocks if overwriting a larger index in place
    for old_b in sorted(blocks_root.glob("b*")):
        if old_b.is_dir() and int(old_b.name[1:]) >= block_id:
            shutil.rmtree(old_b)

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
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if not quiet:
        print(f"[parallax] Indexed {total_targets:,} targets ({total_aa:,} AA) across {block_id} block(s) in {time.perf_counter() - t0:.1f}s -> {out}", flush=True)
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


def _encode_queries(
    recs: list[tuple[str, str]], models: ParallaxModels, genetic_code: int = 1,
    need_3di_prof: bool = True, need_pooled: bool = False,
) -> dict:
    """Single-pass query encoding for arbitrary DNA/RNA lengths & NCBI genetic code."""
    Nq = len(recs)
    q_names = [nm for nm, _ in recs]
    q_nt_lens = np.array([len(seq) for _, seq in recs], dtype=np.int32)
    s_aa_list = []
    for _, seq in recs:
        _, f_aa, _, r_aa = dna_to_2strand_codons(seq, genetic_code=genetic_code)
        s_aa_list.append(f_aa)
        s_aa_list.append(r_aa)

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
    win_frame_conf = np.zeros((W, 3), dtype=np.float32) if need_pooled else np.empty((0, 3), dtype=np.float32)
    if fr_aa and want_neural:
        spans_arg = fr_spans if need_pooled else None
        nsub_arg = (W * 3) if need_pooled else 0
        if need_3di_prof:
            s3_t1, _, cf_l, _, sub_res, prof_l = (models.acquire_runner() if hasattr(models, 'acquire_runner') else models.runner).encode_aa_list(
                fr_aa, need_pssm=False, need_pooled=False,
                sub_spans=spans_arg, n_sub_out=nsub_arg,
                need_3di_prof=True, need_top2_conf=True,
            )
        else:
            s3_t1, _, cf_l, _, sub_res = (models.acquire_runner() if hasattr(models, 'acquire_runner') else models.runner).encode_aa_list(
                fr_aa, need_pssm=False, need_pooled=False,
                sub_spans=spans_arg, n_sub_out=nsub_arg,
                need_top2_conf=False,
            )
            prof_l = None
        for k, (s0, ph, fl) in enumerate(fr_meta):
            sl = slice(s0 + ph, s0 + ph + 3 * fl, 3)
            q_encoded_mask[sl] = 1
            q_3di_flat[sl] = s3_t1[k]
            if need_3di_prof:
                q_conf_flat[sl] = cf_l[k]
            if prof_l is not None and q_3di_prof_flat is not None:
                q_3di_prof_flat[sl] = prof_l[k]
        if need_pooled and not need_3di_prof:
            for spans_k in fr_spans:
                for sub_i, _, _ in spans_k:
                    win_frame_conf.reshape(-1)[sub_i] = 1.0
        if need_pooled and sub_res is not None:
            _, sub_p, _ = sub_res
            win_pooled = sub_p.reshape(W, 3, getattr(models, 'hidden_size', getattr(models.runner, 'hidden_size', 1024)))
            if need_3di_prof:
                fc_flat = np.zeros(W * 3, dtype=np.float32)
                for k_f, spans_k in enumerate(fr_spans):
                    cf_arr = cf_l[k_f]
                    aa_arr = fr_aa[k_f]
                    for sub_i, a0, a1 in spans_k:
                        ok_m = aa_arr[a0:a1] < 20
                        if ok_m.any():
                            fc_flat[sub_i] = float(cf_arr[a0:a1][ok_m].mean())
                win_frame_conf = fc_flat.reshape(W, 3)

    return {
        "q_names": q_names, "q_nt_lens": q_nt_lens, "s_lens": s_lens,
        "s_offsets": s_offsets, "q_aa": q_aa_flat, "q_3di": q_3di_flat, "q_conf": q_conf_flat,
        "q_3di_prof": q_3di_prof_flat, "q_encoded_mask": q_encoded_mask,
        "win_q_idx": np.array(wq_i, dtype=np.int32),
        "win_q_off": np.array(wq_o, dtype=np.int32),
        "win_q_len": np.array(wq_l, dtype=np.int32),
        "win_pooled": win_pooled,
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


def _chain_and_emit_chunk(
    chunk_hits: _compact.Windows | None,
    qdata: dict, q_alpha_joint: np.ndarray, q_alpha_zero: np.ndarray, q_bias: np.ndarray,
    idx: ParallaxIndex, models: ParallaxModels,
    q_gpu: dict | None, use_gpu: bool,
    max_target_seqs: int, max_hsps: int,
    release_multi_block: bool = True, packed: bool = False, span_cache=None,
) -> Iterator[list[dict]] | list[list[dict]] | _compact.Chains:
    """Process a single block's columnar results, then expand by query as needed."""
    h = chunk_hits
    n = len(qdata["q_names"])
    c = None if h is None else _compact.clusters(h, max_target_seqs, rvq_cb=models.rvq_cb)
    if c is None:
        if packed:
            return _compact.chains(None, None, None, None, (), idx.blocks[0], qdata)
        return [[] for _ in range(n)]
    trace, offset = h.trace[c.winners], h.off[c.winners]
    # With one HSP, the winner depends only on rank and score. For
    # multiple HSPs, selection reads the final interval and must wait.
    keep = None
    if max_hsps <= 1:
        keep = _compact.select_hsps(h, c, trace, offset, max_hsps, qdata["q_nt_lens"])
    if len(c.multi):
        blk = h.block
        ha, t_gpu = selected_arrays(blk, models.device if use_gpu else None, h.target[c.winners[c.multi]], models=models)
        use_gpu_blk = use_gpu and (t_gpu is not None) and (q_gpu is not None)
        q_prof = qdata.get("q_3di_prof")
        winners = c.winners[c.multi]
        channel = h.joint[winners]
        wanted = np.ones(len(c.multi), dtype=bool)
        if keep is not None:
            selected = np.zeros(len(c.winners), dtype=bool)
            selected[keep] = True
            wanted = selected[c.multi]
        first = bool(channel[0])
        for is_j in (first, not first):
            take = np.flatnonzero(wanted & (channel == is_j))
            if not len(take):
                continue
            which = winners[take]
            cpq, cpt = h.si[which], h.target[which]
            cpo, cpl = c.start[take], c.length[take]
            tb_go, tb_ge, tb_fs = (CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_FS_J) if is_j else (CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS)
            def walk(cpq, cpt, cpo, cpl):
                if use_gpu_blk and _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
                    return fsw3_traceback_batch_cuda(
                        cpq, cpt, cpo, cpl, q_gpu, t_gpu, ha["t_offsets"],
                        models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                        tb_go, tb_ge, tb_fs, CALIBRATED_STOP_PEN, is_j, q_stride=3,
                    )
                else:
                    qa_use = q_alpha_joint if is_j else q_alpha_zero
                    return fsw3_traceback_batch_fast(
                        cpq, cpt, cpo, cpl, qdata["s_offsets"], qdata["q_aa"], qdata["q_3di"], qa_use, q_bias,
                        ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"],
                        models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                        tb_go, tb_ge, tb_fs, CALIBRATED_STOP_PEN, q_stride=3,
                        q_3di_prof_flat=q_prof,
                    )
            tb_m = _compact.shared_span_trace(span_cache, is_j, (cpq, cpt, cpo, cpl), walk)
            positive = tb_m[:, 4] > 0
            to = c.multi[take[positive]]
            trace[to] = tb_m[positive]
            offset[to] = cpo[positive]
        if len(idx.blocks) > 1 and release_multi_block:
            blk.release_transient()
    if keep is None:
        keep = _compact.select_hsps(h, c, trace, offset, max_hsps, qdata["q_nt_lens"])
    if packed:
        return _compact.chains(h, c, trace, offset, keep, h.block, qdata)
    return _compact.rows(h, c, trace, offset, keep, qdata)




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


def _bind_dp_confidence(models, idx, device):
    # A boundary probe can run before any ordinary alignment. Use this
    # index's confidence scale, never the previous search's (or cold start's).
    lut = rvq_conf_scale_lut(getattr(models, "c_cal", None), getattr(idx, "t_conf_packed", False))
    set_rvq_conf_lut(lut, device=device)
    return lut


def _sparse_ext_cap(n_targets: int) -> int:
    """-k-independent sparse adaptive extension ceiling (4 * SPARSE_TOP_K = 512)."""
    return min(int(n_targets), 4 * SPARSE_TOP_K)


def _apply_multiblock_adaptive_extension(
    g_sp_b: np.ndarray,
    g_sp_t: np.ndarray,
    k_init: int,
    eval_boundary_fn,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the exact single-block saturation rule globally across merged multi-block sparse top-K.

    For each row whose k_init-th global candidate is valid, evaluate its nominal E-value via
    eval_boundary_fn(sat_w, sat_b, sat_t) -> bool[len(sat_w)]. Rows that do NOT saturate are
    truncated at k_init; saturated rows retain their merged candidates up to g_sp_t.shape[1].
    """
    if g_sp_t.size == 0 or g_sp_t.shape[1] <= k_init:
        return g_sp_b, g_sp_t
    W = g_sp_t.shape[0]
    sat_w = np.nonzero(g_sp_t[:, k_init - 1] >= 0)[0]
    if len(sat_w) == 0:
        return g_sp_b[:, :k_init], g_sp_t[:, :k_init]
    sat_b = g_sp_b[sat_w, k_init - 1]
    sat_t = g_sp_t[sat_w, k_init - 1]
    need_sat = np.asarray(eval_boundary_fn(sat_w, sat_b, sat_t), dtype=bool)
    if not need_sat.any():
        return g_sp_b[:, :k_init], g_sp_t[:, :k_init]
    keep_ext = np.zeros(W, dtype=bool)
    keep_ext[sat_w[need_sat]] = True
    out_b = g_sp_b.copy()
    out_t = g_sp_t.copy()
    mask_trim = ~keep_ext
    if mask_trim.any():
        out_b[mask_trim, k_init:] = -1
        out_t[mask_trim, k_init:] = -1
    return out_b, out_t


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
    return compute_tblastx_areas_batch_numba(pq_a, pt_a, _nao[3], t_nt_blk, float(_nao[1]), int(_nao[2]), k0_v, h_v, bool(_nao[5]))


def _is_swapped_nuc_override(nao) -> bool:
    return nao is not None and (nao[0] == "swapped_tblastn" or (nao[0] == "tblastx" and bool(nao[5])))


def _block_prefilter(block, models, windows, host_query, top_k, use_aa, use_3di, stride,
                     csr_gpu, q_gpu, t_gpu, *, host, targets=None, store=False,
                     seed_params=None, ban_masks=None):
    """Run the same seed test with device or host postings, including on late OOM."""
    def settings(csr):
        return (block.n_targets, top_k, csr['max_df'], MIN_UNGAPPED_SCORE, use_aa, use_3di,
                csr['w_m11'], csr['n_m11_keys'], csr['w_3di'], csr['n_3di_keys'], stride)

    if csr_gpu and q_gpu is not None and t_gpu is not None:
        query = dict(q_gpu, q_alpha=q_gpu.get('q_alpha_pref', q_gpu['q_alpha']))
        for attempt in range(2):
            try:
                return prefilter_unified_cuda(
                    *windows, query, t_gpu, csr_gpu, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                    *settings(csr_gpu), keep_ids_on_device=store,
                )
            except torch.cuda.OutOfMemoryError:
                pass  # Drop the traceback and failed workspace before retrying.
            if attempt or not hasattr(models, 'park_runner') or not models.park_runner():
                break
            torch.cuda.empty_cache()
        # Other chunks in the same pass hold this dict too. Clear in place
        # so no references pin the failed table or retry stale workspaces.
        csr_gpu.clear()
        block._gpu_csr = None
        torch.cuda.empty_cache()
    csr = (block.get_transient_csr() if seed_params is None else
           block.get_transient_csr(seed_params=seed_params, ban_masks=ban_masks))
    ha = targets if targets is not None else block._target_views()
    ids, scores = host(
        *windows, *host_query, ha['t_offsets'], ha['t_aa'], ha['t_3di'], ha['t_bias'],
        BLOSUM62_NATS, MAT3DI_NATS, AA_TO_M11,
        *(csr[f'{name}_{field}'] for name in ('m6', 'm6s', 'm6a', 'm6b', 'd5', 'd5s')
          for field in ('ind', 't', 'p')), *settings(csr),
    )
    return torch.from_numpy(ids) if store else (ids, scores)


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
) -> list[list[dict]]:
    """Run one encoded query chunk against one mmap DB block; returns per-query list of surviving window hits."""
    Nq = len(qdata["q_names"])
    W = len(qdata["win_q_idx"])
    per_q_hits = None
    if W == 0 or blk.n_targets == 0:
        return per_q_hits

    dev = models.device
    ha, t_gpu = selected_arrays(blk, dev if use_gpu else None, preselected[2] if preselected is not None else None, models=models)
    set_mgf_rvq_conf_lut(_bind_dp_confidence(models, idx, dev if use_gpu else None))
    use_gpu_blk = use_gpu and (t_gpu is not None) and (q_gpu is not None)

    t1 = time.perf_counter()
    _fm_raw = getattr(models, "fold_manifold", None)
    fm = _fm_raw if (use_joint_channel and use_dense_prefilter and _fm_raw is not None and _fm_raw.supports_block(blk)) else None
    _is_swp_blk = _is_swapped_nuc_override(qdata.get("_nuc_area_override"))
    k_cap = min(blk.n_targets, max(SPARSE_TOP_K, max_target_seqs)) if _is_swp_blk else _sparse_ext_cap(blk.n_targets)
    k_init = k_cap if _is_swp_blk else min(blk.n_targets, SPARSE_TOP_K)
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
            )

        windows = (qdata["win_q_idx"], qdata["win_q_off"], qdata["win_q_len"])
        cand_t, stored_ids, win_tau = _stream.prefilter_with_statistics(
            _run_prefilter, windows, k_init, k_cap, csr_gpu is not None,
            compute_tau_pairs_cpu, *windows, qdata["s_offsets"], qdata["q_aa"], False,
        )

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
                    k_dense = min(blk.n_targets, SPARSE_TOP_K)
                    top_idx = blk.dense_topk_windows(qdata["win_pooled"][vw], k_dense, device=dev)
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
    cpu_arrs = {
        "q_offsets": qdata["s_offsets"], "q_aa": qdata["q_aa"], "q_3di": qdata["q_3di"],
        "q_alpha": q_alpha_joint, "q_bias": q_bias, "q_3di_prof": q_prof,
        "t_offsets": ha["t_offsets"], "t_aa": ha["t_aa"], "t_3di": ha["t_3di"],
        "t_rvq": ha["t_rvq"], "t_bias": ha["t_bias"],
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
            force_fp32=force_fp32,
        )

    sc_evo, sc_jnt = _score_pairs(pair_q, pair_t, pair_off, pair_len, False)
    t_accum["n_dp_pairs"] += len(pair_q)

    if preselected is not None:
        # Compute Bartlett tau_LR ONCE per unique window (instead of redundantly per pair!)
        win_tau = compute_tau_pairs_cpu(
            qdata["win_q_idx"], qdata["win_q_off"], qdata["win_q_len"], qdata["s_offsets"], qdata["q_aa"], False,
        )
    # Self-stopping adaptive extension for windows that filled k_init AND whose k_init-th candidate passed evalue!
    cal_e, cal_j = models.cal_evo, models.cal_joint
    w3_cur = float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX))
    if fm is not None:
        lam_c_x, K_c_x, bonf = fm.corrob_cal(False)
    else:
        lam_c_x, K_c_x = 0.0, 0.0
        m_eff_cur = float(getattr(models, "m_eff_blastx", 2.0)) if use_joint_channel else 1.0
        bonf = max(1.0, min(2.0, m_eff_cur))
    if preselected is None and k_cap > k_init and W > 0:
        ext_thr = min(evalue, 1e-3)
        def _bx_sat_mask(w_rows, b_tids):
            lq = qdata["win_q_idx"][w_rows].astype(np.int32)
            lo = qdata["win_q_off"][w_rows].astype(np.int32)
            ll = qdata["win_q_len"][w_rows].astype(np.int32)
            l_se, l_sj = _score_pairs(lq, b_tids, lo, ll, False, force_fp32=True)
            l_inv_sq = 1.0 / np.sqrt(np.maximum(1.0, win_tau[w_rows]))
            l_ae = _calc_bx_areas_for_pairs(lq, b_tids, qdata, ha, blk, idx, cal_e.K0, cal_e.h_entropy)
            l_ev = clamped_exp_evalue(bonf * cal_e.K0 * l_ae, (cal_e.lam0 * l_inv_sq) * l_se)
            if use_joint_channel:
                l_aj = _calc_bx_areas_for_pairs(lq, b_tids, qdata, ha, blk, idx, cal_j.K0, cal_j.h_entropy)
                l_ev = np.minimum(l_ev, clamped_exp_evalue(bonf * cal_j.K0 * l_aj, (cal_j.lam0 * l_inv_sq) * l_sj))
            return l_ev <= ext_thr

        sat_w = np.nonzero(cand_t[:, k_init - 1] >= 0)[0]
        if len(sat_w) > 0:
            need_ext = sat_w[_bx_sat_mask(sat_w, cand_t[sat_w, k_init - 1].astype(np.int32))]
            if len(need_ext) > 0:
                if stored_ids is not None:
                    rows = torch.as_tensor(need_ext, dtype=torch.long, device=stored_ids.device)
                    ext_t = stored_ids.index_select(0, rows).cpu().numpy()
                else:
                    ext_t, _ = _run_prefilter(
                        qdata["win_q_idx"][need_ext], qdata["win_q_off"][need_ext], qdata["win_q_len"][need_ext], k_cap,
                    )
                ext_t_new = ext_t[:, k_init:]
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
    tau_per_pair = win_tau[pair_wid]
    inv_sq_tau = 1.0 / np.sqrt(np.maximum(1.0, tau_per_pair))
    p_areas_e = _calc_bx_areas_for_pairs(pair_q, pair_t, qdata, ha, blk, idx, cal_e.K0, cal_e.h_entropy)
    _LAM_E_UB = 2.41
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
            x_nm_c = (_LAM_J_UB * lam_c_x * inv_sq_tau) * sc_jnt
            ev_ceil = clamped_exp_evalue(bonf * K_c_x * p_areas_c, harmonic_upper_bound(x_nm_c, fm.b_max))
            ev_thr_b = (float(evalue) * q_err_fac_pre) if q_err_fac_pre is not None else float(evalue)
            cand_b = np.nonzero(ev_ceil <= ev_thr_b)[0]
            del ev_ceil
            if len(cand_b) > 0:
                b_fold[cand_b] = fm.compute_pair_b_nats_blastx(
                    pair_wid[cand_b], pair_t[cand_b], pair_len[cand_b], ha["t_offsets"],
                    qdata.get("win_pooled"), qdata.get("win_frame_conf"), models.c_cal, blk, device=dev,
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
                    b_fold[cand_fp32] = fm.compute_pair_b_nats_blastx(
                        pair_wid[cand_fp32], pair_t[cand_fp32], pair_len[cand_fp32], ha["t_offsets"],
                        qdata.get("win_pooled"), qdata.get("win_frame_conf"), models.c_cal, blk, device=dev,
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
        # Compute evo MGF only where evo nominal can survive (or for all surviving pairs after joint prune)
        e_need = np.nonzero(ev_nom_e[nom_idx] <= evalue)[0]
        lam_ya_ratio = np.full(len(nom_idx), 0.05, dtype=np.float32)
        if len(e_need) > 0:
            gpu_e = solve_yu_altschul_batch_cuda(
                s_pq[e_need], s_pt[e_need], s_po[e_need], s_pl[e_need],
                q_gpu, t_gpu, models.rvq_cb, BLOSUM62_NATS, models.aa_bg, 1.0, False,
            ) if use_gpu_blk else None
            if gpu_e is not None:
                lam_ya_ratio[e_need] = gpu_e
            else:
                lam_ref_e = float(_mgf_root_20x20_exact(np.ascontiguousarray(models.aa_bg, dtype=np.float64), np.ascontiguousarray(models.aa_bg, dtype=np.float64), np.ascontiguousarray(BLOSUM62_NATS, dtype=np.float64)))
                en_idx = nom_idx[e_need]
                den = np.maximum(1e-12, np.float64(cal_e.lam0) * inv_sq_tau[en_idx] * sc_evo[en_idx].astype(np.float64))
                lam_need_e = compute_evo_prescreen_lam_need(
                    bonf * cal_e.K0 * p_areas_e[en_idx], evalue, den, lam_ref_e,
                )
                ck_mask = prescreen_evo_mgf_survivors(
                    s_pq[e_need], s_pt[e_need], s_po[e_need], s_pl[e_need], lam_need_e,
                    qdata["s_offsets"], qdata["q_aa"], ha["t_offsets"], ha["t_aa"], ha["t_rvq"],
                    models.rvq_cb, BLOSUM62_NATS, models.aa_bg, False, t_3di_flat=ha["t_3di"],
                )
                e_full = e_need[ck_mask]
                if len(e_full) > 0:
                    lam_ya_ratio[e_full] = _stream.tiled(
                        solve_yu_altschul_batch_fast, _stream.hardware_bytes(t_gpu), 6, 2,
                        s_pq[e_full], s_pt[e_full], s_po[e_full], s_pl[e_full], qdata["s_offsets"], qdata["q_aa"],
                        ha["t_offsets"], ha["t_aa"], ha["t_rvq"], models.rvq_cb,
                        BLOSUM62_NATS, models.aa_bg, 1.0, False, t_3di_flat=ha["t_3di"],
                    )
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
                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), (derive_3di_ka_equilibrium(MAT3DI_NATS)[0] if qdata.get("_nuc_area_override") is not None else idx.bg3), False, w_3di=w3_cur,
                ) if use_gpu_blk else None
                if gpu_j is not None:
                    lam_3d_ratio[j_need] = gpu_j
                else:
                    lam_3d_ratio[j_need] = solve_joint_product_mgf_ya_fast(
                        s_pq[j_need], s_pt[j_need], s_po[j_need], s_pl[j_need],
                        qdata["s_offsets"], qdata["q_aa"], qdata["q_3di"],
                        q_alpha_joint, q_bias, ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_bias"],
                        BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), (derive_3di_ka_equilibrium(MAT3DI_NATS)[0] if qdata.get("_nuc_area_override") is not None else idx.bg3), False,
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
            _CPU_DP_IS_INT16, use_joint_channel, qdata.get('reflections') if use_gpu_blk else None,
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
    if len(selected):
        fk = nom_idx[selected]
        fpq = pair_q[fk]; fpt = pair_t[fk]; fpo = pair_off[fk]; fpl = pair_len[fk]
        f_chj = chj_arr[selected].astype(bool)
        tb_all = np.zeros((len(fk), 9), dtype=np.int32)
        def trace_targets(wanted=None):
            for is_j in (False, True):
                m = f_chj if is_j else (~f_chj)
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
                    )

        if _swp_rk:
            if _swp_tile_to_rec is not None:
                _rec_of_q = np.array([int(_swp_tile_to_rec.get(nm, i)) for i, nm in enumerate(qdata["q_names"])], dtype=np.int32)
                _subj_key = _rec_of_q[fpq >> 1]
            else:
                _subj_key = fpq >> 1
            front = _compact.target_frontier(fpt, _subj_key, _umax_t, shift=0)
        else:
            front = _compact.target_frontier(fpq, fpt, max_target_seqs)
        if front is None:
            trace_targets()
        else:
            wanted, first = front
            trace_targets(wanted)
            if np.any(tb_all[first, 4] <= 0):
                trace_targets(~wanted)

        per_q_hits = _compact.Windows(blk, fpq, fpt, fpo, fpl, ev_arr[selected], bits_arr[selected], f_chj, tb_all)

    t_accum["t_evalue_s"] += time.perf_counter() - t3
    return per_q_hits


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
    return_hits: bool = True,
    quiet: bool = False,
    return_stats: bool = False,
    _nuc_area_override: tuple | None = None,
):
    """Streaming, block-sharded PARALLAX blastx search (zero tuning knobs, bounded RAM for 100M+ reads & nr!)."""
    if isinstance(num_iterations, bool) or not isinstance(num_iterations, (int, np.integer)) or int(num_iterations) not in (1, 2):
        raise ValueError(f"num_iterations must be 1 or 2 (got {num_iterations!r})")
    t0 = time.perf_counter()
    own_model = models is None
    if own_model:
        models = ParallaxModels(model_dir=model_dir, device=device, quiet=quiet)
    idx = target_index if isinstance(target_index, ParallaxIndex) else ParallaxIndex(target_index, _device=models.device)
    idx.check_model_compatibility(models)
    from ._execution import execution_index, prepare_inputs
    n_files = len(idx.blocks)
    cols = parse_outfmt(outfmt)
    eff_max_hsps = max(int(max_hsps), 64) if keep_nonoverlapping_hsps else max(1, int(max_hsps))

    use_gpu = str(models.device).startswith("cuda") and torch.cuda.is_available() and (_CUDA_LIB is not None)
    dev = torch.device(models.device if use_gpu else "cpu")

    out_fh = None
    close_out = False
    if out_tsv is not None:
        out_fh, close_out = _open_text_out(out_tsv)

    keep_lines_in_mem = bool(return_hits) or (out_tsv is None)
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
        t_accum["t_encode_s"] += time.perf_counter() - te0
        return qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias

    def _upload_q(qdata, q_alpha_joint, q_alpha_pref, q_bias):
        if not use_gpu or len(qdata["win_q_idx"]) == 0:
            return None
        torch.cuda.set_device(dev.index if dev.index is not None else torch.cuda.current_device())
        torch.cuda.empty_cache()
        qg = {
            "s_offsets": torch.from_numpy(qdata["s_offsets"]).to(dev),
            "q_aa": torch.from_numpy(qdata["q_aa"]).to(dev),
            "q_3di": torch.from_numpy(qdata["q_3di"]).to(dev),
            "q_alpha": torch.from_numpy(q_alpha_joint).to(dev),
            "q_alpha_pref": torch.from_numpy(q_alpha_pref).to(dev),
            "q_bias": torch.from_numpy(q_bias).to(dev),
        }
        if qdata.get("q_3di_prof") is not None:
            qg["q_3di_prof"] = torch.from_numpy(qdata["q_3di_prof"]).to(dev)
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
    e_work = max(float(evalue), 1e-3, float(inc_ev_eff)) if (n_iters > 1 and use_joint_channel) else float(evalue)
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
                        cand_hsps.append(h_1)
                    else:
                        ev1_adj = min(1e300, float(h_1["evalue"]) * n_rd_f)
                        if ev1_adj <= e_work:
                            h_c = dict(h_1); h_c["evalue"] = ev1_adj
                            cand_hsps.append(h_c)
                else:
                    cand_hsps.append(h_1)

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
                    h_c = dict(h_n); h_c["evalue"] = ev_fl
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
                qg_p, use_gpu, t_accum, retain_postings=retain_postings, prev_survivors=ps0, pass2_joint_only=pass2_joint_only, skip_keys=(skip_by_bi.get(0) if skip_by_bi is not None else None),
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
        k_sp_g = min(idx.n_targets, max(SPARSE_TOP_K, k_work)) if swapped else _sparse_ext_cap(idx.n_targets)
        k_sp_init = k_sp_g if swapped else min(idx.n_targets, SPARSE_TOP_K)
        k_dn_g = min(idx.n_targets, SPARSE_TOP_K)
        w_has = (np.linalg.norm(qd_p["win_pooled"], axis=2) > 1e-6).any(axis=1) if (use_dense_prefilter and use_joint_channel and W_ch > 0) else np.zeros(0, dtype=bool)
        vw = np.nonzero(w_has)[0] if len(w_has) else np.empty(0, dtype=np.int64)
        _sp_g = choose_block_seed_params(idx.total_aa)
        sparse, dense = BlockTopK(k_sp_g), BlockTopK(k_dn_g)
        _ban_g = _get_ban_masks(idx, dev if use_gpu else None, models)
        for blk in idx.blocks:
            t_gpu_b = blk._seed_store(dev, models=models) if use_gpu else None
            ugb = use_gpu and (t_gpu_b is not None) and (qg_p is not None)
            csr_g_b = blk.get_gpu_csr(dev, seed_params=_sp_g, ban_masks=_ban_g, store=t_gpu_b, models=models, retain=False) if ugb else None
            if W_ch > 0 and blk.n_targets > 0:
                ct_b, cs_b = _block_prefilter(
                    blk, models, (qd_p['win_q_idx'], qd_p['win_q_off'], qd_p['win_q_len']),
                    (qd_p['s_offsets'], qd_p['q_aa'], qd_p['q_3di'],
                     qa_p_p if use_joint_channel else qa_z_p, qb_p),
                    min(blk.n_targets, k_sp_g), not pass2_joint_only, use_joint_channel, 3,
                    csr_g_b, qg_p, t_gpu_b, host=prefilter_unified_fast,
                    seed_params=_sp_g, ban_masks=_ban_g,
                )
                sparse.add(blk.block_id, ct_b, cs_b)
                del ct_b, cs_b
            if len(vw) > 0 and blk.n_targets > 0 and not swapped:
                di_b, ds_b = blk.dense_topk_windows(qd_p["win_pooled"][vw], min(blk.n_targets, k_dn_g), device=dev, return_scores=True)
                dense.add(blk.block_id, di_b, ds_b)
                del di_b, ds_b
            blk.release_transient()
            del t_gpu_b, csr_g_b
        g_sp_b, g_sp_t = sparse.result()
        g_dn_b, g_dn_t = dense.result()
        if g_sp_t.size > 0 and g_sp_t.shape[1] > k_sp_init:
            _win_tau_g = compute_tau_pairs_cpu(qd_p["win_q_idx"], qd_p["win_q_off"], qd_p["win_q_len"], qd_p["s_offsets"], qd_p["q_aa"], False)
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
                        )
                    _inv_s = 1.0 / np.sqrt(np.maximum(1.0, _win_tau_g[_w_s]))
                    _ae_s = _calc_bx_areas_for_pairs(_q_s, _t_s, qd_p, _ha_s, _blk_s, idx, cal_e.K0, cal_e.h_entropy)
                    _ev_s = clamped_exp_evalue(_bonf_g * cal_e.K0 * _ae_s, (cal_e.lam0 * _inv_s) * _se_s)
                    if use_joint_channel:
                        _aj_s = _calc_bx_areas_for_pairs(_q_s, _t_s, qd_p, _ha_s, _blk_s, idx, cal_j.K0, cal_j.h_entropy)
                        _ev_s = np.minimum(_ev_s, clamped_exp_evalue(_bonf_g * cal_j.K0 * _aj_s, (cal_j.lam0 * _inv_s) * _sj_s))
                    out_n[_sel] = _ev_s <= _ext_thr_g
                    _blk_s.release_transient()
                return out_n
            g_sp_b, g_sp_t = _apply_multiblock_adaptive_extension(g_sp_b, g_sp_t, k_sp_init, _eval_sat_bx)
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
            elif g_dn_b.size > 0:
                m_dn = (g_dn_b == bi) & (g_dn_t >= 0)
                if m_dn.any():
                    wi_d, _ = np.nonzero(m_dn)
                    pw_l.append(vw[wi_d].astype(np.int32)); pt_l.append(g_dn_t[m_dn].astype(np.int32))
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
            ord_d = np.lexsort((po, pt, pq))
            pw = pw[ord_d]; pq = pq[ord_d]; pt = pt[ord_d]; po = po[ord_d]; pl = pl[ord_d]
            keep = np.empty(len(pq), dtype=bool); keep[0] = True
            keep[1:] = (pq[1:] != pq[:-1]) | (pt[1:] != pt[:-1]) | (po[1:] != po[:-1])
            bh = _search_chunk_against_block(
                qd_p, qa_j_p, qa_p_p, qa_z_p, qb_p,
                blk, idx, models, e_work, k_work,
                use_joint_channel, use_dense_prefilter, use_layer2_comp, use_layer3_rev,
                qg_p, use_gpu, t_accum,
                preselected=(pw[keep], pq[keep], pt[keep], po[keep], pl[keep]),
                pass2_joint_only=pass2_joint_only,
                skip_keys=(skip_by_bi.get(bi) if skip_by_bi is not None else None),
            )
            if seed_hits_out is not None and e_work > _e_seed_cap:
                bh_s = _filter_windows_evalue(bh, _e_seed_cap)
                ch_bs = _chain_and_emit_chunk(
                    bh_s, qd_p, qa_j_p, qa_z_p, qb_p,
                    idx, models, qg_p, use_gpu, k_work, eff_max_hsps,
                    release_multi_block=False, packed=True,
                )
                seed_hits_out[0].add(ch_bs)
            ch_b = _chain_and_emit_chunk(
                bh, qd_p, qa_j_p, qa_z_p, qb_p,
                idx, models, qg_p, use_gpu, k_work, eff_max_hsps,
                release_multi_block=False, packed=True,
            )
            merged_p.add(ch_b)
            blk.release_transient()
        return merged_p

    def _refine_bx_chunk(r1_hits: list[list[dict]], qdata_0: dict, qa_j_0: np.ndarray, qb_0: np.ndarray, q_gpu_0: dict | None = None, r1_seed_hits: list[list[dict]] | None = None, release_runner_after: bool = False):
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
                allow_lazy_runner=True,
            )
            if own_model and release_runner_after and _it == n_iters and models.runner is not None:
                models.runner = None
                if use_gpu:
                    torch.cuda.empty_cache()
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
            if _it < n_iters and use_gpu and q_gpu_cur is not None:
                q_gpu_cur = {
                    **q_gpu_cur,
                    "q_3di": torch.from_numpy(q3_cur).to(dev),
                    "q_3di_prof": torch.from_numpy(qp_cur).to(dev),
                    "q_alpha": torch.from_numpy(qa_j_cur).to(dev),
                    "q_bias": torch.from_numpy(qb_cur).to(dev),
                }

            if 'reflections' in qdata_0:
                reflected = qdata_0['reflections']
                reflected.refine(ref_q, qdata_0, qa_j_0, qb_0, qd_a, qa_j_a, qb_a)
                qd_a['reflections'] = reflected
            qg_a = _upload_q(qd_a, qa_j_a, qa_p_a, qb_a)
            round_m = _run_bx_pass_chunk(qd_a, qa_j_a, qa_p_a, qa_z_a, qb_a, qg_a, prev_by_bi=pr["prev_surv_by_bi"], pass2_joint_only=True, skip_by_bi=pr.get("skip_keys_by_bi"))
            del qg_a
            packed = None
            if isinstance(merged_hits, _compact.Chains):
                from ._host_arrays import merge_translated_hits_fast
                packed = merge_translated_hits_fast(r1_hits_by_q, merged_hits, round_m, ref_q, pr,
                                                    blk_digs[0], n_iters, e_work, k_work, eff_max_hsps)
            if packed is not None:
                merged_hits = packed
            else:
                merged_hits = _merge_bx_pass2_hits(r1_hits_by_q, round_m, ref_q, pr["loci_by_ai"], pr["self_digs_by_ai"])
            act_cand = ref_q
        return merged_hits

    def _emit_chunk(chained_all: list[list[dict]]):
        nonlocal n_hits_written
        if (isinstance(chained_all, _compact.Chains) and not keep_lines_in_mem
                and cols == DEFAULT_OUTFMT_COLS):
            written = chained_all.write_default(out_tsv, out_fh, float(evalue), max_targets=(int(max_target_seqs) if int(max_target_seqs) < k_work else None))
            if written is not None:
                n_hits_written += written
                return
        for qh in chained_all:
            if not qh:
                continue
            # Apply user's -e and -k output filters ONLY on emission (strict -e / -k invariance!)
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
            for h in qh:
                line = format_hit_line(h, cols)
                n_hits_written += 1
                if out_fh is not None:
                    out_fh.write(line + "\n")
                if keep_lines_in_mem:
                    out_lines.append(line)

    try:
        from itertools import chain
        chunks = _sequence_chunks(query_fasta, chunk_nt)
        first = next(chunks, None)
        prepared = None
        if first is not None:
            chunks = chain((first,), chunks)
        has_queries = first is not None
        retain_postings = isinstance(target_index, ParallaxIndex) or (has_queries and not first[1])
        if not has_queries or not idx.blocks:
            pass
        else:
            idx, prepared = prepare_inputs(idx, use_gpu, lambda: _encode_chunk(first[0]))
        del first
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
                if own_model and exhausted:
                    models.runner = None
                q_gpu = _upload_q(qdata, q_alpha_joint, q_alpha_pref, q_bias)
                if n_iters > 1 and use_joint_channel and use_gpu:
                    qdata['reflections'] = _compact.Reflections()
                r1_seed_c1 = [] if (n_iters > 1 and e_work > _e_seed_cap) else None
                chained_r1 = _run_bx_pass_chunk(qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias, q_gpu, seed_hits_out=r1_seed_c1)
                chained_all = _refine_bx_chunk(chained_r1, qdata, q_alpha_joint, q_bias, q_gpu_0=q_gpu, r1_seed_hits=r1_seed_c1[0] if r1_seed_c1 else None, release_runner_after=exhausted)
                del q_gpu
                _emit_chunk(chained_all)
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
                    _emit_chunk(merged_all)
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
                            if qdata.get("q_3di_prof") is not None:
                                save_d["q_3di_prof"] = qdata["q_3di_prof"]
                            np.savez(td / f"q_{ci:06d}.npz", **save_d)
                            (td / f"n_{ci:06d}.json").write_text(json.dumps(qdata["q_names"]))
                            chunk_nqs.append(len(recs))
                            n_chunks += 1
                            del qdata, q_alpha_joint, q_alpha_zero, q_bias, save_d
                        if own_model:
                            models.runner = None

                        def _load_chunk_npz(prefix: str, ci_i: int):
                            with np.load(td / f"{prefix}_{ci_i:06d}.npz") as zf:
                                qd = {
                                    "q_names": json.loads((td / f"n_{prefix}_{ci_i:06d}.json").read_text()) if prefix != "q" else json.loads((td / f"n_{ci_i:06d}.json").read_text()),
                                    "q_nt_lens": zf["q_nt_lens"], "s_lens": zf["s_lens"],
                                    "s_offsets": zf["s_offsets"], "q_aa": zf["q_aa"],
                                    "q_3di": zf["q_3di"],
                                    "q_conf": zf["q_conf"] if "q_conf" in zf.files else np.ones(len(zf["q_aa"]), dtype=np.float32),
                                    "q_encoded_mask": zf["q_encoded_mask"] if "q_encoded_mask" in zf.files else np.ones(len(zf["q_aa"]), dtype=np.uint8),
                                    "q_3di_prof": zf["q_3di_prof"] if "q_3di_prof" in zf.files else None,
                                    "win_q_idx": zf["win_q_idx"], "win_q_off": zf["win_q_off"],
                                    "win_q_len": zf["win_q_len"],
                                    "win_pooled": zf["win_pooled"] if "win_pooled" in zf.files else np.empty((0, 3, 1), dtype=np.float32),
                                    "win_frame_conf": zf["win_frame_conf"] if "win_frame_conf" in zf.files else np.empty((0, 3), dtype=np.float32),
                                }
                                qaj = zf["q_alpha_joint"]
                                qap = zf["q_alpha_pref"] if "q_alpha_pref" in zf.files else qaj
                                qbi = zf["q_bias"]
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
                            with np.load(td / f"{prefix}_{ci:06d}.npz") as z:
                                lengths = z["q_nt_lens"]
                            result = _compact.JoinedChains(len(names), k_work)
                            for bi, path in slices.get((label, ci), ()):
                                with np.load(path) as z:
                                    result.add(_compact.Chains(idx.blocks[bi], names, lengths,
                                                               z["starts"], z["rows"], z["scores"]))
                            return result

                        def _run_block_outer_pass(prefix: str, chunk_ids: list[int], out_h_prefix: str, prev_by_ci_bi=None, pass2_joint_only: bool = False, skip_by_ci_bi=None, out_seed_prefix: str | None = None):
                            t_mp0 = time.perf_counter()
                            _mc_swp = _is_swapped_nuc_override(_nuc_area_override)
                            k_sp_g = min(idx.n_targets, max(SPARSE_TOP_K, k_work)) if _mc_swp else _sparse_ext_cap(idx.n_targets)
                            k_sp_init = k_sp_g if _mc_swp else min(idx.n_targets, SPARSE_TOP_K)
                            k_dn_g = min(idx.n_targets, SPARSE_TOP_K)
                            _sp_g = choose_block_seed_params(idx.total_aa)
                            _ban_g = _get_ban_masks(idx, dev if use_gpu else None, models)
                            chunk_vws: dict[int, np.ndarray] = {}
                            for ci in chunk_ids:
                                with np.load(td / f"{prefix}_{ci:06d}.npz") as zf:
                                    wp = zf["win_pooled"] if "win_pooled" in zf.files else np.empty((0, 3, 1), dtype=np.float32)
                                    wh = (np.linalg.norm(wp, axis=2) > 1e-6).any(axis=1) if (use_dense_prefilter and use_joint_channel and len(wp) > 0) else np.zeros(0, dtype=bool)
                                    chunk_vws[ci] = np.nonzero(wh)[0] if len(wh) else np.empty(0, dtype=np.int64)
                            # Stage 1 (block-outer): prefilter ALL chunks against each block once!
                            for bi, blk in enumerate(idx.blocks):
                                t_gpu_b = blk._seed_store(dev, models=models) if use_gpu else None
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
                                            seed_params=_sp_g, ban_masks=_ban_g,
                                        )
                                        pf_d["ct"] = ct_b; pf_d["cs"] = cs_b
                                        del q_gpu
                                    if len(vw) > 0 and blk.n_targets > 0:
                                        if _is_swapped_nuc_override(_nuc_area_override):
                                            _sw_w, _sw_t = blk.dense_topk_windows_per_target(qdata["win_pooled"][vw], SPARSE_TOP_K, device=dev)
                                            pf_d["sw_w"] = vw[_sw_w].astype(np.int32); pf_d["sw_t"] = _sw_t.astype(np.int32)
                                        else:
                                            di_b, ds_b = blk.dense_topk_windows(qdata["win_pooled"][vw], min(blk.n_targets, k_dn_g), device=dev, return_scores=True)
                                            pf_d["di"] = di_b; pf_d["ds"] = ds_b
                                    np.savez(td / f"pf_{prefix}_{bi:04d}_{ci:06d}.npz", **pf_d)
                                    del qdata, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias, pf_d
                                blk.release_transient()
                                del t_gpu_b, csr_g_b
                            # Merge per-chunk global top-K + optional prev_surv!
                            for ci in chunk_ids:
                                sparse, dense = BlockTopK(k_sp_g), BlockTopK(k_dn_g)
                                sw_by_bi = {}
                                for bi in range(len(idx.blocks)):
                                    pfp = td / f"pf_{prefix}_{bi:04d}_{ci:06d}.npz"
                                    with np.load(pfp) as pz:
                                        if "ct" in pz.files: sparse.add(bi, pz["ct"], pz["cs"])
                                        if "di" in pz.files: dense.add(bi, pz["di"], pz["ds"])
                                        if "sw_w" in pz.files:
                                            sw_by_bi[bi] = pfp
                                    if bi not in sw_by_bi:
                                        pfp.unlink(missing_ok=True)
                                g_sp_b, g_sp_t = sparse.result()
                                g_dn_b, g_dn_t = dense.result()
                                qd_mc = None
                                if g_sp_t.size > 0 and g_sp_t.shape[1] > k_sp_init and np.any(g_sp_t[:, k_sp_init - 1] >= 0):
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
                                                )
                                            _inv_s = 1.0 / np.sqrt(np.maximum(1.0, _wt_mc[_w_s]))
                                            _ae_s = _calc_bx_areas_for_pairs(_q_s, _t_s, qd_mc, _ha_s, _blk_s, idx, cal_e.K0, cal_e.h_entropy)
                                            _ev_s = clamped_exp_evalue(_bnf_mc * cal_e.K0 * _ae_s, (cal_e.lam0 * _inv_s) * _se_s)
                                            if use_joint_channel:
                                                _aj_s = _calc_bx_areas_for_pairs(_q_s, _t_s, qd_mc, _ha_s, _blk_s, idx, cal_j.K0, cal_j.h_entropy)
                                                _ev_s = np.minimum(_ev_s, clamped_exp_evalue(_bnf_mc * cal_j.K0 * _aj_s, (cal_j.lam0 * _inv_s) * _sj_s))
                                            out_n[_sel] = _ev_s <= _thr_mc
                                            _blk_s.release_transient()
                                        return out_n
                                    g_sp_b, g_sp_t = _apply_multiblock_adaptive_extension(g_sp_b, g_sp_t, k_sp_init, _eval_sat_mc)
                                    del qaj_mc, qap_mc, qaz_mc, qbi_mc, qg_mc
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
                                    elif g_dn_b.size > 0:
                                        m_dn = (g_dn_b == bi) & (g_dn_t >= 0)
                                        if m_dn.any():
                                            wi_d, _ = np.nonzero(m_dn)
                                            pw_l.append(vw[wi_d].astype(np.int32)); pt_l.append(g_dn_t[m_dn].astype(np.int32))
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
                                    ord_d = np.lexsort((po, pt, pq))
                                    pw = pw[ord_d]; pq = pq[ord_d]; pt = pt[ord_d]; po = po[ord_d]; pl = pl[ord_d]
                                    keep = np.empty(len(pq), dtype=bool); keep[0] = True
                                    keep[1:] = (pq[1:] != pq[:-1]) | (pt[1:] != pt[:-1]) | (po[1:] != po[:-1])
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
                                    if qcur_p.exists():
                                        with np.load(qcur_p) as zc:
                                            q3_c = zc["q_3di"].copy(); qp_c = zc["q_3di_prof"].copy()
                                            qaj_c = zc["q_alpha_joint"].copy(); qb_c = zc["q_bias"].copy()
                                    else:
                                        q3_c = qd0["q_3di"].copy(); qp_c = qd0["q_3di_prof"].copy()
                                        qaj_c = qaj0.copy(); qb_c = qb0.copy()
                                    seed_src_ci = _load_hits(_mc_seed_pfx or "h1", ci)
                                    qg_ci = None
                                    if use_gpu:
                                        qd_cur_v = {**qd0, "q_3di": q3_c, "q_3di_prof": qp_c}
                                        qg_ci = _upload_q(qd_cur_v, qaj_c, qap0, qb_c)
                                    pr_ci = build_blastx_round_profiles(
                                        act_cand_mc[ci], seed_src_ci, k_work, prev_sigs_mc[ci], qd0, qaj_c,
                                        q3_c, qp_c, qb_c,
                                        idx, models, inc_ev_eff, n_iters, seed_guar_mc[ci],
                                        q_gpu=qg_ci, use_gpu=use_gpu,
                                        use_dense_prefilter=use_dense_prefilter, defer_barycenter=True,
                                        allow_lazy_runner=True,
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
                                        np.savez(qcur_p, q_3di=q3_c, q_3di_prof=qp_c, q_alpha_joint=qaj_c, q_bias=qb_c)
                                    sd_a = {
                                        "q_nt_lens": qd_a["q_nt_lens"], "s_lens": qd_a["s_lens"],
                                        "s_offsets": qd_a["s_offsets"], "q_aa": qd_a["q_aa"],
                                        "q_3di": qd_a["q_3di"], "q_conf": qd_a["q_conf"],
                                        "q_encoded_mask": qd_a["q_encoded_mask"],
                                        "q_alpha_joint": qa_j_a, "q_alpha_pref": qa_p_a,
                                        "q_bias": qb_a, "win_q_idx": qd_a["win_q_idx"],
                                        "win_q_off": qd_a["win_q_off"], "win_q_len": qd_a["win_q_len"],
                                        "win_pooled": qd_a["win_pooled"], "win_frame_conf": qd_a["win_frame_conf"],
                                        "q_3di_prof": qd_a["q_3di_prof"],
                                    }
                                    np.savez(td / f"{pfx}_{ci:06d}.npz", **sd_a)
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
                                        torch.cuda.empty_cache()
                                if not active_chunks:
                                    break
                                _flush_mc_bary_wave()
                                _run_block_outer_pass(pfx, active_chunks, hpfx, prev_by_ci_bi="disk", pass2_joint_only=True, skip_by_ci_bi="disk")

                        # Stream the final merge in query order, including chunks
                        # without a single active query (or any hits at all).
                        for ci in range(n_chunks):
                            first = _load_hits("h1", ci)
                            if ci in pr_meta_by_ci:
                                ref_q_ci, loci_ci, sdigs_ci = pr_meta_by_ci.pop(ci)
                                refined = _load_hits(hpfx, ci, pfx)
                                _emit_chunk(_merge_bx_pass2_hits(first, refined, ref_q_ci, loci_ci, sdigs_ci))
                                del refined
                            else:
                                _emit_chunk(first)
                            del first
    finally:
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

    use_gpu = str(models.device).startswith("cuda") and torch.cuda.is_available() and (_CUDA_LIB is not None)
    dev = torch.device(models.device if use_gpu else "cpu")
    if use_gpu:
        torch.cuda.set_device(dev.index if dev.index is not None else torch.cuda.current_device())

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
                "s_offsets": torch.from_numpy(out["s_offsets"]).to(dev),
                "q_aa": torch.from_numpy(out["q_aa"]).to(dev),
                "q_3di": torch.from_numpy(out["q_3di"]).to(dev),
                "q_alpha": torch.from_numpy(out["q_alpha"]).to(dev),
                "q_alpha_pref": torch.from_numpy(out["q_alpha_pref"]).to(dev),
                "q_bias": torch.from_numpy(out["q_bias"]).to(dev),
            }
            if out["q_3di_prof"] is not None:
                qg["q_3di_prof"] = torch.from_numpy(out["q_3di_prof"]).to(dev)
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
        bg3_cal = idx_cal.bg3.astype(np.float64)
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
        c3 = np.bincount(te_3di & 0x1F, minlength=20)[:20].astype(np.float64) + 1.0
        bg3_cal = c3 / c3.sum()
        t_gpu_evo = None if not use_gpu else {
            "t_offsets": torch.from_numpy(te_off).to(dev), "t_aa": torch.from_numpy(te_aa).to(dev),
            "t_3di": torch.from_numpy(te_3di).to(dev), "t_rvq": torch.from_numpy(te_rvq.view(np.int16)).to(dev),
            "t_bias": torch.from_numpy(te_bias).to(dev),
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
        "t_offsets": torch.from_numpy(tj_off).to(dev), "t_aa": torch.from_numpy(tj_aa).to(dev),
        "t_3di": torch.from_numpy(tj_3di).to(dev), "t_rvq": torch.from_numpy(tj_rvq.view(np.int16)).to(dev),
        "t_bias": torch.from_numpy(tj_bias).to(dev),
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
