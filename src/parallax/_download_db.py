"""Zero-dependency, integrity-verified prebuilt database downloader for PARALLAX.

- Imports strictly Python stdlib (zero torch, transformers, numba, or extra PyPI deps).
- Supports GitHub Releases (`provider="github"`) and future multi-part Hugging Face Hub
  archives (`provider="huggingface"` with `parts: [{"url": ..., "sha256": ...}]`).
- Enforces strict tarfile safety before extracting a single byte (rejects path traversal,
  absolute paths, Windows drive prefixes, symlinks, hardlinks, and device/FIFO members).
- Verifies streaming SHA-256, supports HTTP Range resume on `.part` files, and atomically
  promotes extracted directories via temporary sibling rename.
"""
from __future__ import annotations

import hashlib
import os
import posixpath
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

_GH_DB_RELEASE_BASE = "https://github.com/openevidence/parallax/releases/download/v0.13.0"

# Data-driven database manifest. `list_databases()` surfaces only currently downloadable entries.
DB_REGISTRY: dict[str, dict] = {
    "swissprot": {
        "title": "UniProtKB/Swiss-Prot 2026_04 (Full ProstT5-24L index; works for both default and --fast)",
        "release": "2026_04",
        "license": "CC BY 4.0 (UniProt Consortium)",
        "provider": "github",
        "mode": "full",
        "scoring_version": 11,
        "archive_name": "swissprot_2026_04_v11.pxdb.tar.gz",
        "subdir": "swissprot_2026_04_v11.pxdb",
        "size_bytes": 761133819,
        "url": f"{_GH_DB_RELEASE_BASE}/swissprot_2026_04_v11.pxdb.tar.gz",
        "sha256": "adbcbe841fa8f87838b58515a98fec7e9f97484971b82ef6feb3d16b9fb3deb4",
    },
    "swissprot-fast": {
        "title": "UniProtKB/Swiss-Prot 2026_04 (Sequence-only fast CPU index; for --fast)",
        "release": "2026_04",
        "license": "CC BY 4.0 (UniProt Consortium)",
        "provider": "github",
        "mode": "aa_only",
        "scoring_version": 11,
        "archive_name": "swissprot_2026_04_aa_only.pxdb.tar.gz",
        "subdir": "swissprot_2026_04_aa_only.pxdb",
        "size_bytes": 116909369,
        "url": f"{_GH_DB_RELEASE_BASE}/swissprot_2026_04_aa_only.pxdb.tar.gz",
        "sha256": "43fa959300c4e2920ed29372916118cdada97572d047d92abfb0226f60a35bda",
    },
}


def default_db_dir() -> Path:
    env = os.environ.get("PARALLAX_DB_DIR")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "parallax" / "db"


def list_databases() -> dict[str, dict]:
    """Return currently downloadable prebuilt databases (entries with live URLs or parts)."""
    return {
        k: dict(v)
        for k, v in DB_REGISTRY.items()
        if v.get("url") or v.get("parts")
    }


def _check_dir_writable(target_dir: Path) -> None:
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        probe = target_dir / f".parallax_write_probe_{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as exc:
        raise PermissionError(
            f"Destination directory '{target_dir}' is not writable ({exc}). "
            "Pass --out <writable_dir> or set PARALLAX_DB_DIR."
        ) from exc


def validate_tar_member(member: tarfile.TarInfo, extract_root: Path) -> Path:
    """Strictly validate a single tar member before extracting anything."""
    name = member.name
    if not name or "\x00" in name:
        raise ValueError(f"Unsafe tar member name: {name!r}")
    if name.startswith(("/", "\\")):
        raise ValueError(f"Absolute path rejected in tar archive: {name!r}")
    if len(name) >= 2 and name[1] == ":" and name[0].isalpha():
        raise ValueError(f"Drive-prefixed path rejected in tar archive: {name!r}")
    norm = posixpath.normpath(name.replace("\\", "/"))
    parts = [p for p in norm.split("/") if p]
    if any(p == ".." for p in parts):
        raise ValueError(f"Path traversal rejected in tar archive: {name!r}")
    if member.issym() or member.islnk():
        raise ValueError(f"Symlink/hardlink rejected in tar archive: {name!r}")
    if not (member.isfile() or member.isdir()):
        raise ValueError(f"Unsupported special tar entry type rejected: {name!r}")
    root_res = extract_root.resolve()
    dest = (root_res / norm).resolve()
    try:
        dest.relative_to(root_res)
    except ValueError as exc:
        raise ValueError(f"Tar member escapes destination root: {name!r}") from exc
    return dest


def safe_extract_tar_gz(archive_path: Path, staging_dir: Path) -> list[Path]:
    """Validate every member first, then safely extract regular files & dirs into staging_dir."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        validated: list[tuple[tarfile.TarInfo, Path]] = [
            (m, validate_tar_member(m, staging_dir)) for m in members
        ]
        for m, dest in validated:
            if m.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(m)
                if src_f is None:
                    raise ValueError(f"Failed to read regular tar member: {m.name!r}")
                with src_f, open(dest, "wb") as fout:
                    shutil.copyfileobj(src_f, fout, length=1 << 20)
                extracted.append(dest)
    return extracted


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file_resumable(
    url: str,
    dest_file: Path,
    expected_sha256: str | None = None,
    quiet: bool = False,
    timeout: int = 60,
) -> str:
    """Stream-download URL to dest_file via `.part` with optional HTTP Range resume & SHA-256 check."""
    _check_dir_writable(dest_file.parent)
    part = dest_file.with_name(dest_file.name + ".part")
    existing = part.stat().st_size if part.is_file() else 0

    headers = {"User-Agent": "parallax-align/0.13.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing > 0:
            part.unlink(missing_ok=True)
            existing = 0
            req = urllib.request.Request(url, headers={"User-Agent": "parallax-align/0.13.0"})
            resp = urllib.request.urlopen(req, timeout=timeout)
        else:
            raise

    with resp:
        status = getattr(resp, "status", 200)
        resuming = (status == 206 and existing > 0)
        mode = "ab" if resuming else "wb"
        written = existing if resuming else 0
        cl_hdr = resp.headers.get("Content-Length")
        total = (written + int(cl_hdr)) if cl_hdr and cl_hdr.isdigit() else None

        with open(part, mode) as fout:
            while True:
                buf = resp.read(1 << 20)
                if not buf:
                    break
                fout.write(buf)
                written += len(buf)
                if not quiet and total and total > 0:
                    pct = min(100.0, 100.0 * written / total)
                    print(f"\r[PARALLAX download] {dest_file.name}: {written/1e6:.1f}/{total/1e6:.1f} MB ({pct:.1f}%)", end="", file=sys.stderr, flush=True)
        if not quiet and total:
            print("", file=sys.stderr)
        if total is not None and written < total:
            raise OSError(
                f"Incomplete download for {dest_file.name}: received {written} of {total} bytes; "
                f"partial file preserved at {part} for resume."
            )

    actual_sha = sha256_file(part)
    if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
        part.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for {dest_file.name}: expected {expected_sha256}, got {actual_sha}. "
            "Corrupt partial download removed; please retry."
        )
    os.replace(part, dest_file)
    return actual_sha


def download_db(
    name: str,
    dest_dir: str | Path | None = None,
    fast: bool = False,
    url_override: str | None = None,
    sha256_override: str | None = None,
    force: bool = False,
    quiet: bool = False,
) -> Path:
    """Download, verify SHA-256, safely extract, and atomically install a prebuilt PARALLAX index."""
    resolved_name = f"{name}-fast" if (fast and f"{name}-fast" in DB_REGISTRY) else name
    if resolved_name not in DB_REGISTRY and url_override is None:
        avail = ", ".join(sorted(list_databases()))
        raise ValueError(f"Unknown database {name!r}. Available: {avail}")
    meta = dict(DB_REGISTRY.get(resolved_name, {}))
    parts = meta.get("parts") if url_override is None else None
    url = url_override or meta.get("url")
    expected_sha = sha256_override or meta.get("sha256")
    if not url and not parts:
        raise RuntimeError(
            f"Prebuilt download URL for {resolved_name!r} is not configured in this build. "
            "Pass url_override or build locally with `parallax makedb`."
        )

    root = Path(dest_dir).expanduser() if dest_dir is not None else default_db_dir()
    _check_dir_writable(root)
    subdir = meta.get("subdir") or f"{resolved_name}.pxdb"
    final_dir = root / subdir
    if final_dir.is_dir() and (final_dir / "manifest.json").is_file() and not force:
        if not quiet:
            print(f"[PARALLAX download-db] Using cached index at {final_dir}", file=sys.stderr)
        return final_dir

    arc_name = meta.get("archive_name") or f"{resolved_name}.pxdb.tar.gz"
    arc_path = root / arc_name
    part_files: list[Path] = []
    try:
        if parts:
            # Multi-part archive assembly (used by Hugging Face Hub sharded databases such as UniRef50)
            for idx_p, pspec in enumerate(parts):
                pf = root / f".{arc_name}.shard{idx_p:03d}"
                part_files.append(pf)
                download_file_resumable(pspec["url"], pf, expected_sha256=pspec.get("sha256"), quiet=quiet)
            tmp_cat = root / f".{arc_name}.cat.{os.getpid()}"
            with open(tmp_cat, "wb") as fout:
                for pf in part_files:
                    with open(pf, "rb") as fin:
                        shutil.copyfileobj(fin, fout, length=1 << 20)
            if expected_sha and sha256_file(tmp_cat).lower() != expected_sha.lower():
                tmp_cat.unlink(missing_ok=True)
                raise ValueError(f"Combined archive SHA-256 mismatch for {arc_name}")
            os.replace(tmp_cat, arc_path)
        else:
            download_file_resumable(url, arc_path, expected_sha256=expected_sha, quiet=quiet)

        stage_dir = Path(tempfile.mkdtemp(prefix=f".{subdir}.tmp.", dir=str(root)))
        try:
            safe_extract_tar_gz(arc_path, stage_dir)
            cand = stage_dir / subdir
            if not cand.is_dir():
                dirs = [p for p in stage_dir.iterdir() if p.is_dir()]
                if len(dirs) == 1 and (dirs[0] / "manifest.json").is_file():
                    cand = dirs[0]
                elif (stage_dir / "manifest.json").is_file():
                    cand = stage_dir
                else:
                    raise ValueError(f"Extracted archive for {resolved_name!r} does not contain a valid .pxdb manifest.json")
            if final_dir.exists():
                old_dir = root / f".{subdir}.old.{os.getpid()}"
                os.replace(final_dir, old_dir)
                try:
                    os.replace(cand, final_dir)
                finally:
                    shutil.rmtree(old_dir, ignore_errors=True)
            else:
                os.replace(cand, final_dir)
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
    finally:
        arc_path.unlink(missing_ok=True)
        for pf in part_files:
            pf.unlink(missing_ok=True)

    if not quiet:
        print(f"[PARALLAX download-db] Ready: {final_dir}", file=sys.stderr)
    return final_dir
