# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.29.1-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.29.1)
[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper_PDF-v0.2.0_preprint-b31b1b.svg)](https://github.com/openevidence/parallax/blob/main/paper/PARALLAX.pdf)

**PARALLAX** is a **zero-tuning-knob** structural–evolutionary sequence aligner for **`blastx`**, **`blastp`**, **`tblastn`**, and **`tblastx`**. It writes standard 12-column BLAST tabular (`outfmt 6`) output from one default, plus an explicit zero-neural **`--fast`** CPU mode and prebuilt database downloads (`parallax download-db`).

Default mode pairs a frozen **ProstT5-24L** encoder (MIT weights, 1.13 GiB) with memory-mapped indexing (5 B/res), GPU virtual-paged seeding, and Bayesian soft-3Di frameshift DP.

Passing `--fast` runs a pure C++ BLOSUM62 projective posterior-evidence frameshift engine with zero GPU and zero `torch`, `transformers`, or `numba` import.

https://github.com/user-attachments/assets/7d64a236-d0f8-4a0d-b248-22f9737d34d3

*PARALLAX — Two atoms of iron (4:17 explainer; [full 1080p60 master MP4](https://github.com/openevidence/parallax/releases/download/v0.5.0/PARALLAX_explainer_1080p60.mp4)).*

```bash
pip install parallax-align
```

---

## What's New in v0.29.1

- **Portable Packed ProstT5 Across PyTorch 2.5–2.16:** Verifies the packed Triton encoder directly against the installed Transformers backbone and uses unsplit cuBLASLt reductions plus selectable `rms1024` accumulation order, eliminating silent fallback on PyTorch 2.5.1 / Triton 3.1 / Transformers 4.48.3 with zero cross-`--block-aa` drift across layouts.
- **Record-Wise Fixed-Order Quantization & 5×–11× Faster Repartition `--resume` (Net -144 Production LOC):** Replaces height-dependent matrix-product PQ/RVQ assignment and interval certificates with a single fixed binary32 FMA order (`_assignment.py`) and cross-block/repartition transfer. Splitting 1 → 4 blocks (+1,000 seqs) drops from 59.363 s to **11.157 s** (**5.32×** faster) and merging 4 → 1 blocks drops from 57.454 s to **5.323 s** (**10.79×** faster, 4,326 → **2,970 MiB** VRAM, -949.0 MB host RAM), both 100% byte-exact to fresh rebuilds.
- **Honest Tradeoff & Full Verification:** Unsplit portable reductions and row-local quantization add +4.97 s on a fresh 20k L40S build (53.398 → 58.368 s) while lowering host RAM (5,861.2 → **5,715.5 MB**) and GPU VRAM (4,326 → **4,324 MiB**). All 5/5 null classes have 0 false calls (identical to v0.29.0); 415 passed, 1 skipped GPU pytest + CPU wave-split PASS (ABI 18/7/11).

### v0.29.1 Paired CLI Repartition & `makedb` Summary (L40S, vs. v0.29.0)

| Benchmark | v0.29.0 | v0.29.1 | Notes |
|---|---:|---:|---|
| CATH40 4-block → 1-block merge (`--resume`) wall (L40S) | 57.454 s | 5.323 s | 10.79× faster, 2970 MiB VRAM, byte-exact DB |
| CATH40 4-block → 1-block merge (`--resume`) host RSS (L40S) | 5859.2 MB | 4910.2 MB | -949.0 MB host RAM, -1356 MiB VRAM |
| CATH40 1-block → 4-block split (`--resume`) wall (L40S) | 59.363 s | 11.157 s | 5.32× faster, 4198 MiB VRAM, byte-exact DB |
| CATH40 1-block → 4-block split (`--resume`) host RSS (L40S) | 5722.0 MB | 5286.4 MB | -435.6 MB host RAM |
| CATH40 fresh 20k `makedb` host RSS (L40S) | 5861.2 MB | 5715.5 MB | -145.8 MB host RAM, 4324 MiB VRAM (58.368 s wall) |

### Highlights from v0.29.0

- **Exact Incremental `makedb --resume` & Streamed Product Quantization (Pure Python, Zero C++/CUDA/ABI Changes):** Row-local IEEE-754 interval certificates (`_certificate.py`) and cryptographic build recipes (`_index_reuse.py`) let `parallax makedb --resume` reuse verified completed blocks and unchanged certified records across updated FASTAs with 100% byte-exact parity to fresh builds.
- **12.89× Faster Incremental Updates & Bounded Streamed Host RAM:** Updating a 68,706-target CATH40 database (+1,500 new sequences) on L40S drops from 183.371 s to **14.231 s** (**12.89×** faster) at 4,320 MiB VRAM and 5,715.7 MB host RAM, while streamed fresh builds also run faster (183.371 → **180.375 s**) with -445.2 MB lower host RAM (6,434.0 → **5,988.8 MB**) and byte-exact index & search outputs.
- **Full Verification:** Full PyTorch 2.x FP32/TF32 strictness & parked-runner guards; all 5/5 null classes 100% identical to v0.28.1; 405 passed, 1 skipped GPU pytest + CPU wave-split PASS (ABI 18/7/11).

### v0.29.0 Paired Incremental & Streamed `makedb` Summary (L40S, vs. v0.28.1)

| Benchmark | v0.28.1 | v0.29.0 | Notes |
|---|---:|---:|---|
| CATH40 68.7k `makedb --resume` (+1.5k) wall (L40S) | 183.371 s | 14.231 s | 12.89× faster, byte-exact DB & search TSV |
| CATH40 68.7k `makedb --resume` (+1.5k) host RSS (L40S) | 6434.0 MB | 5715.7 MB | -718.3 MB host RAM, 4320 MiB VRAM |
| CATH40 68.7k fresh `makedb` wall (L40S) | 183.371 s | 180.375 s | Faster fresh build, byte-exact DB |
| CATH40 68.7k fresh `makedb` host RSS (L40S) | 6434.0 MB | 5988.8 MB | -445.2 MB host RAM via streamed PQ |

### Highlights from v0.28.1

- **Apple Silicon (`arm64`) Wheel Release & Bounded <= 5 GiB GPU VRAM:** Fixes a 1-ULP Apple Accelerate AMX tie assertion in `tests/test_device_workspace.py` (0 bytes algorithm `src/` change vs. v0.28.0; exact bit-for-bit parity against full `torch.bmm` plus exact-zero tie-breaking verified) so all Linux, macOS Intel, and macOS Apple Silicon wheels publish cleanly with v0.28.0's 29%–45% lower peak GPU VRAM.

### Highlights from v0.28.0

- **Bounded <= 5 GiB GPU VRAM for Search & Indexing (Pure Python, Zero C++/CUDA/ABI Changes):** Aliases aligned attention and FFN scratch in the packed Triton encoder, tiles RVQ posterior quantization and in-place PQ distance fitting/encoding, centers target embeddings in place, and shards GPU seed CSR tables with exact global `max_df` filtering and live VRAM headroom checks.
- **29%–45% Lower Peak Process VRAM & 100% SHA-256 Bit-Identical Outputs:** On one-shot L40S CLI runs against 558k Swiss-Prot, peak `nvidia-smi` VRAM drops 8,662 → **4,766 MiB** (-45.0%, 77.440 → **70.228 s**) on *Sulfolobus* CDS and 8,068 → **4,554 MiB** (-43.6%, 60.636 → **59.860 s**) on 10k `blastp`, with CATH40 dropping to 4,220–4,246 MiB and 5k `makedb` dropping 5,822 → **4,124 MiB** — all 100% SHA-256 bit-identical.
- **Honest Tradeoffs & Full Verification:** Full 558k Swiss-Prot `makedb` (-61.5% VRAM) trades +4.34% wall time and 1.12M-target 2-block search trades +12.4% wall time; multi-chunk searches on high-VRAM GPUs retain CSR slabs (9.56–9.86 GiB) for speed while bounding to <= 5 GiB on tight / 8 GB GPUs. All 5/5 null classes are 100% identical; 351 passed, 1 skipped GPU pytest + CPU wave-split PASS (ABI 18/7/11).

### v0.28.0 Paired One-Shot CLI Peak VRAM & Speed Summary (L40S, vs. v0.27.0)

| Benchmark | v0.27.0 | v0.28.0 | Notes |
|---|---:|---:|---|
| *Sulfolobus* CDS × 558k `blastx` peak VRAM (L40S) | 8662 MiB | 4766 MiB | -45.0% VRAM, 77.440 → 70.228 s, SHA-256 exact |
| 10k × 558k Swiss-Prot `blastp` peak VRAM (L40S) | 8068 MiB | 4554 MiB | -43.6% VRAM, 60.636 → 59.860 s, SHA-256 exact |
| CATH40 5% fs `blastx` peak VRAM (L40S) | 6842 MiB | 4246 MiB | -37.9% VRAM, SHA-256 exact |
| CATH40 `blastp` peak VRAM (L40S) | 6062 MiB | 4220 MiB | -30.4% VRAM, 7.652 → 6.820 s, SHA-256 exact |
| Fresh 5k `makedb` peak VRAM (L40S) | 5822 MiB | 4124 MiB | -29.2% VRAM, 15.453 → 15.127 s, byte-exact index |

### Highlights from v0.27.0

- **Bit-Exact `--fast` Pure-CPU Acceleration (SeqCPU ABI 11):** Adds 4-wide AVX2 context matching (runtime-dispatched with clean scalar fallback), exact same-diagonal span coverage, and an L2-resident lossless `TripleSets` projection oracle amortized against block residue count so small databases never slow down.
- **Bounded Residency & Molecule-Complete Pagination:** Evicts scanned block pages with `madvise(MADV_DONTNEED)` while keeping open block mappings resilient to index touches, rebuilds, or unlinks; paginates post-prefilter alignment into molecule-complete pages; and uses `max(csize, FAST_DEFAULT_CHUNK_NT)` by default (honoring explicit `chunk_size`).
- **4/4 Paired `--fast` Suites Faster, Lower RAM & 100% SHA-256 Bit-Identical:** On 8 CPU threads, 10k × 558k Swiss-Prot `blastp` drops 79.3353 → **37.9688 s** (**2.089×** total; ~1.5–1.6× from native mechanisms + ~1.4× from removing dense-batch rescans) and host RSS drops 1,014.5 → **744.4 MB**. *Sulfolobus* CDS drops 19.7882 → **15.6301 s** (1.266×, -181 MB RAM), and small `CATH40` `blastp` / `blastx` run 1.318× / 1.121× faster with 0 output diffs.
- **Full Verification:** All 5/5 `--fast` null classes are 100% identical; 87 passed fast CPU pytest + CPU wave-split PASS; GCC (AVX2 & scalar) and Clang `-Wall -Wextra -Werror` clean.

### v0.27.0 Paired `--fast` CPU Summary (8 Threads, ABBA, vs. v0.26.0)

| Benchmark | v0.26.0 | v0.27.0 | Notes |
|---|---:|---:|---|
| 10k × 558k Swiss-Prot `blastp` wall (`--fast`) | 79.3353 s | 37.9688 s | 2.089× faster, 2,528,192 hits SHA-256 exact |
| 10k × 558k Swiss-Prot `blastp` host RSS (`--fast`) | 1014.5 MB | 744.4 MB | -270.1 MB host RAM |
| *Sulfolobus* CDS × 558k `blastx` wall (`--fast`) | 19.7882 s | 15.6301 s | 1.266× faster, 290,909 hits SHA-256 exact |
| *Sulfolobus* CDS × 558k `blastx` host RSS (`--fast`) | 766.8 MB | 586.2 MB | -180.6 MB host RAM |
| CATH40 `blastp` wall (`--fast`) | 1.4087 s | 1.0684 s | 1.318× faster, SHA-256 exact |
| CATH40 150bp `blastx` wall (`--fast`) | 0.6634 s | 0.5917 s | 1.121× faster, SHA-256 exact |

### Highlights from v0.26.0

- **Bit-Exact GPU Search & Startup Acceleration (Native ABI 18 / Arrays ABI 7):** Register-packed warp strips for profile DP, 256-bin prefilter task locality, exact GPU target-bias reconstruction, fused PQ dense ranking + CUB top-K selection, zero-copy CUDA index transfers, deferred Numba imports, and cached scalar MGF roots.
- **11/11 H100 3× Alternating Suites Faster & 100% SHA-256 Bit-Identical:** On 10k × 558k `blastp -n 2`, wall drops 39.8613 → **32.8318 s** (**1.214×**; non-encoder search 27.1123 → **20.1558 s**, **1.345×**) and host RAM drops 7,971.0 → **7,589.6 MB** (-381.4 MB) at identical active VRAM (9.495 GB). SCOPe40 (2.2322 → **1.9274 s**), CATH40 (2.7693 → **2.4466 s**), and all 4 translated CDS suites (*Sulfolobus* 47.3592 → **45.1177 s**) are all faster with 0 output changes.
- **Faster Cold CLI Startup & Full Verification:** Fresh CLI searches run **1.480×** faster on `blastp` (6.599 → 4.459 s) and **1.190×** faster on `blastx` (10.923 → 9.180 s) on L40S with SHA-256 identity. All 5/5 null classes (including `-k` prefix invariance) are 100% identical; 314 passed, 1 skipped GPU pytest + CPU wave-split PASS; `-Wall -Wextra -Werror` clean.

### v0.26.0 Paired H100 3× Alternating & L40S Fresh CLI Summary (vs. v0.25.1)

| Benchmark | v0.25.1 | v0.26.0 | Notes |
|---|---:|---:|---|
| 10k × 558k `blastp -n 2` wall (H100 3× alt) | 39.8613 s | 32.8318 s | 1.214× faster (non-enc 1.345×), SHA-256 exact |
| 10k × 558k `blastp -n 2` host RSS (H100 3× alt) | 7971.0 MB | 7589.6 MB | -381.4 MB host RAM, 9.495 GB active VRAM |
| 10k × 558k `blastp -n 1` wall (H100 3× alt) | 26.9183 s | 24.8521 s | 1.083× faster, SHA-256 exact |
| SCOPe40 `blastp` wall (H100 3× alt) | 2.2322 s | 1.9274 s | 1.158× faster, SHA-256 exact |
| CATH40 `blastp` wall (H100 3× alt) | 2.7693 s | 2.4466 s | 1.132× faster, SHA-256 exact |
| *Sulfolobus* CDS wall (H100 3× alt) | 47.3592 s | 45.1177 s | 1.050× faster, SHA-256 exact |
| *M. pneumoniae* CDS wall (H100 3× alt) | 17.9689 s | 17.2511 s | 1.042× faster, SHA-256 exact |
| Fresh CLI `blastp` 200q (L40S) | 6.599 s | 4.459 s | 1.480× faster, SHA-256 exact |
| Fresh CLI `blastx` 150bp (L40S) | 10.923 s | 9.180 s | 1.190× faster, SHA-256 exact |

### Highlights from v0.25.1

- **Exact `-k` (`--max-target-seqs`) Prefix Invariance for `blastp` and `blastx` (Zero New Constants):** Decouples dense retrieval (2 × SPARSE_TOP_K), saturated sparse adaptive extension (4 × SPARSE_TOP_K), Pass-2 Layer-3 pruning, and non-swapped `blastx` pre-chaining caps from `-k`, applying `-k` strictly on final emission after exact `(evalue, -bitscore, sseqid)` tie sorting. (Swapped `tblastn` / `tblastx` paths are not yet `-k`-prefix-invariant.)
- **Zero `-k` Top-10 or Prefix Drift on `blastp` and `blastx` (26/26 Pairs):** Across k = 10, 50, 128, 500, 1000, and 2000 (`-n 1` and `-n 2`, 1-block and 3-block, 5k, CATH40, and Swiss-Prot 1k), `-k k1` is the exact k1-target prefix of `-k k2` (0 mismatched queries, 0 top-10 symdiff, 0.0 bitscore drift vs. up to 251 symdiff on `-n 1` and 24 symdiff / 1.1 bits on `-n 2` in v0.25.0).
- **H100 3× Alternating Parity & Honest Tradeoffs:** At default `-k 500`, every H100 suite equals or improves accuracy and hits (10k × 558k: 37.4353 → **37.3208 s**, +3,419 hits; SCOPe40 SF 0.64123 → **0.64145**, 2.1145 → **2.0930 s**; CATH40 `blastp` SF 0.61145 → **0.61157**). At `-k 1000`, SCOPe40 SF rises 0.64033 → **0.64074**, while dense non-disjoint CATH40 shifts -0.056 pp (`blastp`) / -0.131 pp (5% fs) at identical F1@1e-3 because candidate admission no longer scales with `-k`; *Sulfolobus* / *M. pneumoniae* CDS add ~6% wall time from unpruned window tracebacks before chaining.
- **Full Verification:** All 5 null classes are 100% identical to v0.25.0; 300 passed, 1 skipped GPU pytest (including CPU wave-split); pure Python (0 bytes C++/CUDA change; ABI 17/6/10).

### v0.25.1 Paired `-k` Invariance & H100 3× Alternating Summary (vs. v0.25.0)

| Benchmark | v0.25.0 | v0.25.1 | Notes |
|---|---:|---:|---|
| 5k `blastp -n 1` k10 vs k1000 top-10 symdiff (L40S) | 251 | 0 | 74 → 0 mismatched queries |
| 5k `blastp -n 2` k10 vs k1000 top-10 symdiff (L40S) | 24 | 0 | 6 → 0 bitscore drifts (max 1.1 → 0.0 bits) |
| CATH40 `blastp` k10 vs k2000 top-10 symdiff (L40S) | 13 | 0 | 2 → 0 bitscore drifts (max 0.8 → 0.0 bits) |
| Swiss-Prot 1k k10 vs k2000 top-10 symdiff (L40S) | 17 | 0 | 3 → 0 mismatched queries |
| 10k × 558k `blastp -n 2` wall (H100 3× alt) | 37.4353 s | 37.3208 s | +3,419 hits, identical VRAM (9.49 / 10.31 GB) |
| SCOPe40 `blastp` SF AUC1 (-k 500, H100 3× alt) | 0.64123 | 0.64145 | 2.1145 → 2.0930 s, F1@1e-3 0.92480 == 0.92480 |
| CATH40 `blastp` SF AUC1 (-k 500, H100 3× alt) | 0.61145 | 0.61157 | F1@1e-3 0.92461 == 0.92461 |
| CATH40 5% fs SF AUC1 (-k 500, H100 3× alt) | 0.51678 | 0.51684 | F1@1e-3 0.87541 == 0.87541 |
| *Sulfolobus* CDS wall (H100 3× alt) | 42.0090 s | 44.5829 s | +518 pairs@1e-3 (460,268 → 460,786) |

### Highlights from v0.25.0

- **Zero-Spill Globally Canonical Multi-Block `makedb` (`_canonical_index.py`):** Streams FASTAs with a two-pass byte-offset indexer (~32 B/seq; 256-bucket radix for `.gz`/streams) so fresh default-`--block-aa` (250M AA) multi-block `.pxdb` indexes land already sorted in canonical order (0 B `$TMPDIR` scratch spill, eliminating ~18.85 GB temp writes at 10M targets; the compact 5k 4-block and 16-block zero-spill checks below lower `DEFAULT_BLOCK_AA_LIMIT` to match `--block-aa`).
- **Demand-Driven Tight-VRAM Runner Parking (`ParallaxModels.park_runner`):** When a caller-held `ParallaxModels` hits tight GPU memory during a multi-block sweep (or CUDA OOM on block upload), PARALLAX transiently parks encoder weights and reloads lazily on the next encode—0 parks on repeated single-block calls.
- **10M-Target Preloaded Python API in 12 GiB Free VRAM (Standalone L4):** Searching 10,055,898 targets (3.67B AA, 15 blocks) × 96 queries with preloaded `ParallaxModels` completes **30/30 GPU posting builds (0 CPU fallbacks)** in **123.42 s** (`blastp`, 7.71 GB RAM) and **130.08 s** (`blastx`, 7.40 GB RAM), 100% SHA-256 identical to CLI (standalone measurement without a v0.24.0 pair).
- **Full Single-Block Parity & Verification:** All 14/14 H100 3× alternating benchmarks (including Dev EVE) and all 4 `--fast` 4-CDS runs are 100% SHA-256 identical to v0.24.0 at identical VRAM; all 5 null classes are identical; 297 passed, 1 skipped pytest; pure Python (0 bytes C++/CUDA change; ABI 17/6/10).

### v0.25.0 Paired Zero-Spill `makedb` & 10M-Target Summary (L40S / L4 / H100 vs. v0.24.0)

| Benchmark | Previous | v0.25.0 | Notes |
|---|---:|---:|---|
| Fresh 4-block `makedb` `$TMPDIR` temp files | 1 | 0 | `is_identity_direct = True` (6-way SHA-256 exact) |
| Fresh 16-block `makedb` `$TMPDIR` temp files | 1 | 0 | `is_identity_direct = True` (6-way SHA-256 exact) |
| Fresh shuffled 4-block `makedb` `$TMPDIR` temp files | 1 | 0 | `is_identity_direct = True` (6-way SHA-256 exact) |
| Fresh `.fasta.gz` 4-block `makedb` `$TMPDIR` temp files | 1 | 0 | 256-bucket radix, `is_identity_direct = True` |
| 10,055,898 targets × 96 `blastp` preloaded API (L4 12 GiB free, standalone) | — | 123.42 s | 30/30 GPU CSR, 7.71 GB RAM, SHA-256 == CLI |
| 10,055,898 targets × 96 `blastx` preloaded API (L4 12 GiB free, standalone) | — | 130.08 s | 30/30 GPU CSR, 7.40 GB RAM, SHA-256 == CLI |
| 10,055,898 targets × 96 `blastp` CLI (L4 12 GiB free, standalone) | — | 129.34 s | 30/30 GPU CSR, 7.54 GB RAM, 7.63 GB res VRAM |
| 10,055,898 targets × 96 `blastx` CLI (L4 12 GiB free, standalone) | — | 133.56 s | 30/30 GPU CSR, 8.18 GB RAM, 7.25 GB res VRAM |
| 10,000,000 distinct-sequence canonical planner (CPU, standalone) | — | 124.92 s | +1.08 GB peak RSS delta (4 canonical blocks) |
| 10k × 558k `blastp -n 2` (H100 3× alt) | 41.7590 s | 42.1520 s | SHA-256 identical (9.48 / 10.28 GB) |
| Dev EVE 7.5 Mb (H100 3× alt) | 104.8381 s | 104.8453 s | SHA-256 identical (5.54 / 6.30 GB) |
| 5k-protein `makedb` (H100 3× alt) | 6.6061 s | 6.8230 s | Identical VRAM (5.26 / 11.05 GB) |

### Highlights from v0.24.0

- **Exact Sharding & Target-Order Invariance (1 = 4 = 16 = shuffled-16 blocks):** Canonical execution units (`_execution.py`) and streaming top-K merging (`_topk.py`) make all 4 layouts 100% SHA-256 identical across 5 L40S suites (0 diffs vs. up to 1,023 in v0.23.0) while running 16-block search **1.58×–2.58× faster** (all 5 suites fit within one 250M-residue execution unit, so 16 physical files are searched as one unit).
- **Streamed Multi-Block & Cold-Start Fixes:** Streamed 7,541-query 1-block vs. 4-block E-value drift drops **85 → 0**, and cold-start multi-block confidence-table divergence drops **148 → 0**.
- **10M-Target Search in Bounded GPU Memory (Standalone CLI):** On an L4 (12 GiB cap emulated on 24 GB hardware; standalone measurement without a v0.23.0 pair), 10,055,898 targets (3.67B AA, 18 blocks) × 96 queries finishes in **122.82 s** (`blastp`, 7.63 GB reserved VRAM, 7.77 GB RAM) and **108.82 s** (`blastx`, 7.25 GB reserved VRAM, 8.16 GB RAM).
- **Single-Block Parity & Warm Repeat Retention:** All 13/13 H100 single-block benchmarks and Dev EVE are 100% SHA-256 identical to v0.23.0 at identical VRAM (9.48 / 10.28 GB on 10k `-n 2`, with a ~0.8 s per-process target-digest setup at 558k). Loaded single-unit indexes retain their GPU residue copy unless VRAM is tight (L40S warm repeats: 1.004×–1.010× of v0.23.0, SHA-256 exact).
- **Honest Scope:** `--block-aa` sets on-disk shard size while search merges blocks up to 250M residues; unsorted or small (<250M AA) multi-file indexes spill temporary normalized columns (~5.2 B/res) into `$TMPDIR`; caller-held preloaded models can fall back to CPU posting builds under a 12 GiB cap. Pure Python (0 bytes C++/CUDA change; ABI 17/6/10 unchanged).

### v0.24.0 Paired Multi-Block Sharding & 10M-Target Summary (L40S / L4 / H100 vs. v0.23.0)

| Benchmark | Previous | v0.24.0 | Diffs vs. 1-Block |
|---|---:|---:|---:|
| Swiss-Prot 1k 16-block (L40S) | 20.195 s | 10.115 s | 156 → 0 (shuf16: 1023 → 0) |
| CATH40 protein 16-block (L40S) | 10.824 s | 4.273 s | 4 → 0 (shuf16: 41 → 0) |
| CATH40 translated 16-block (L40S) | 26.360 s | 12.128 s | 10 → 0 (shuf16: 63 → 0) |
| CATH40 5% frameshift 16-block (L40S) | 20.376 s | 12.930 s | 0 → 0 (shuf16: 2 → 0) |
| SCOPe40 16-block (L40S) | 11.229 s | 4.353 s | 6 → 0 (shuf16: 8 → 0) |
| Streamed 7,541q 1-block vs. 4-block E-value diffs (L40S) | 85 | 0 | 85 → 0 |
| Cold-start multi-block `blastp` symdiff (L40S) | 148 | 0 | 148 → 0 |
| 10,055,898 targets (3.67B AA, 18 blocks) × 96 `blastp` (L4 CLI, standalone) | — | 122.82 s | 7.632 GB res / 7.77 GB RAM |
| 10,055,898 targets (3.67B AA, 18 blocks) × 96 `blastx` (L4 CLI, standalone) | — | 108.82 s | 7.246 GB res / 8.16 GB RAM |
| 10k × 558k `blastp -n 2` (H100 3× alt, 1-block) | 38.3375 s | 39.1392 s | SHA-256 identical (9.48 / 10.28 GB) |
| Dev EVE 7.5 Mb (H100 3× alt, 1-block) | 105.659 s | 105.758 s | SHA-256 identical (5.16 / 5.66 GB) |

### Highlights from v0.23.0

- **Packed Length-Derived T5 Encoder (`_lt.py`, `_relative.py`, `_checkpoint.py`, `esm3di.py`):** Pins cuBLASLt BF16 projections to fixed length-derived capacities (persistent handles, memoized keys, load-time plan checks), pads head tiles, groups SM8x 64-key Triton reductions into 8×8, and aligns subwindow summation order across packed and fallback paths. On the packed Triton CUDA path, encoding is bitwise invariant to batch neighbors (**0** diffs across 47,751 residues) and eliminates GPU `tblastn` 50-vs.-400 query-batch drift (**0** differing rows).
- **1.25× Faster Encoding & Lower GPU Memory (H100 3× Warm Alternating):** On 10,000 × 558,661 Swiss-Prot `blastp` (`-n 2`), encoding speeds up **1.25×** (14.24 → **11.43 s**), wall drops 39.25 → **36.43 s** (**274.5 q/s**), active VRAM stays 8.83 GB, and PyTorch caching-allocator reservation drops 22.49 → **9.58 GB** (-57.4%). True active VRAM drops on `makedb` 5k (6.59 → **4.90 GB**, 7.54 → **6.29 s**) and `Dev EVE` (6.96 → **5.17 GB**, 113.27 → **102.03 s**).
- **Frameshift-Repaired Locus Re-Encoding (`_iterative.py`, `engine.py` — No New Sensitive Constant):** Reconstructs stop-free peptides per Pass-1 aligned span (**99/100**, **100/100**, **100/100** close-gene operons tried at 0/20/40-nt gaps), re-encodes them in packed Triton batches on CUDA, accepts repairs strictly when mean confidence beats both prior tokens and the best single frame (GC-rich 95% GC3 5%-indel SF **0.4989**), and keeps CLI *Sulfolobus* active VRAM flat (**6.90 == 6.90 GB**, reserved 19.01 → **7.87 GB**).
- **Frameshift Homology Breakthrough:** On 500-query `CATH40-fs5` (H100 3× alternating), **strict non-self** superfamily AUC1 jumps 0.2728 → **0.3273** (**+5.45 pp**) and **default** jumps 0.3354 → **0.5168** (**+18.14 pp**, F1@1e-3 0.7367 → **0.8754**). Real *Synechocystis* 5% fs vs. 558k gains **+22.7%** pairs@1e-3 (**109,111 → 133,885**); 10,000 noisy 3%-indel reads gain **+39,401** pairs@1e-3 (+7.56%, **0** reads lost, 140.3 → **138.4 s**).
- **Honest Scope & Tradeoffs:** On H100, `blastp`, CATH40 150 bp / 300 bp reads, and all 4 `--fast` 4-CDS runs are SHA-256 bit-identical to v0.22.0; frameshift repair also rewrites loci in intact `blastx` genes (e.g., 75/1,000 CATH40 and 148/2,317 *Sulfolobus* genes, changing 8 of 14 H100 outputs while matching v0.22.0 byte-for-byte with repair off). Other GPU generations (e.g., B200) can vary on ~0.39% of borderline 3Di labels at unchanged accuracy. On `CATH40-fs5`, restored sensitivity adds 1 borderline decoy@1e-3 (0 → 1, 0@1e-5; intact `CATH40-bx` drops 8 → **7**) and more wrong-fold pairs@1e-3 (strict 23 → 71, default 23 → 209); repaired runs add modest wall time (`CATH40-fs5` 4.25 → 5.07 s, *Sulfolobus* 41.29 → 43.16 s).

#### Packed Encoder & Frameshift Repair Paired Benchmarks (H100 3× Warm Alternating, v0.22.0 vs. v0.23.0)

| Benchmark (H100 3× Alternating Median) | v0.22.0 Wall / Active / Res. VRAM | **v0.23.0 Wall / Active / Res. VRAM** | Key Accuracy / Output Parity |
|---|---:|---:|---:|
| **10k × 558k `blastp` (`-n 2`)** | 39.25 s / 8.83 / 22.49 GB | **36.43 s / 8.83 / 9.58 GB** | Enc 14.24 → **11.43 s**; SHA-256 exact |
| **Database Build (`makedb` 5k)** | 7.54 s / 6.59 / 13.57 GB | **6.29 s / 4.90 / 5.19 GB** | **-1.69 GB** active VRAM, **-8.38 GB** reserved |
| **Dev EVE Contigs (1,500q)** | 113.27 s / 6.96 / 8.62 GB | **102.03 s / 5.17 / 5.66 GB** | AUPRC **0.2578**, Rec **0.1867**, FP **5** |
| **SCOPe40 2.08 `blastp` (1,000q)** | 2.15 s / 6.72 / 8.02 GB | **2.08 s / 5.06 / 6.00 GB** | SF **0.6412**, F1 **0.9248** (SHA-256 exact) |
| **CATH40 `blastp` (1,000q)** | 1.95 s / 6.59 / 7.88 GB | **1.99 s / 5.03 / 5.84 GB** | SF **0.6114**, F1 **0.9246** (SHA-256 exact) |
| **CATH40 `blastx` Full (1,000q)** | 5.94 s / 6.52 / 14.34 GB | **6.17 s / 5.04 / 5.97 GB** | SF **0.5976**, decoys 8 → **7** |
| **CATH40 ONT 5% fs (500q, strict)** | 4.03 s / 6.74 / 13.91 GB | **4.28 s / 5.02 / 6.28 GB** | SF 0.2728 → **0.3273** (+5.45 pp) |
| **CATH40 ONT 5% fs (500q, default)** | 4.25 s / 6.74 / 13.91 GB | **5.07 s / 5.02 / 6.28 GB** | SF 0.3354 → **0.5168**, F1 **0.8754** |
| ***Synechocystis* 5% fs vs. 558k** | 25.72 s / 8.38 / 18.77 GB | **27.06 s / 8.75 / 9.87 GB** | Pairs@1e-3 109,111 → **133,885** (+22.7%) |
| ***Sulfolobus* CDS vs. 558k** | 41.29 s / 9.16 / 19.00 GB | **43.16 s / 9.16 / 10.11 GB** | Hits@1e-5 **1569**; CLI active **6.90 == 6.90 GB** |

### Highlights from v0.22.0

- **Posterior-Evidence `--fast` Pure-CPU Engine (`libparallax_seqcpu` ABI v10):** Replaces the fixed top-128 donor cap in direct `--fast` search with a query-length adaptive reserve and a fused, coherent leave-target-out posterior likelihood model calibrated for correlated paralog families. Across all 6 structural suites on 32 CPU threads (zero GPU), every superfamily AUC1 and F1@1e-3 rises vs. v0.21.0 (F1 +1.48 to +5.12 pp, beating DIAMOND `--ultra -F 15` on all 6/6 superfamily AUC1s and 5/6 F1@1e-3 — 11 of 12, trailing by 0.27 pp on 150 bp: 0.5556 vs. 0.5583 — with 0 strict decoys@1e-5 and fewer wrong folds) while running 1.08×–2.15× faster.
- **Up to 5.41× Faster `--fast` Read Search & Powered Correlated-Family Nulls:** On 33,333 simulated 150-nt reads vs. 558,661 Swiss-Prot proteins (3× warm alternating 32t medians), `--fast` drops from 63.74 to **11.78 s** (**5.41×** vs. v0.21.0; **4.31×** faster than DIAMOND 2.1.3 `--ultra -F 15` at 50.78 s and **1.30×** faster than DIAMOND `--sensitive` at 15.35 s) while finding **10,315** reads@1e-5 (vs. 9,609 DIAMOND `--ultra` and 8,710 `--sensitive`). On 4-species unseen CDS, `--fast` runs **1.86×–2.39×** faster (mean wall 8.51 → **4.18 s**) at 0.5484 mean discovery@1e-5 (still ahead of DIAMOND `--ultra -F 15` 0.5429 and MMseqs2 0.4901). On 30,000 distinct shuffled Swiss-Prot genes vs. 558k Swiss-Prot (nominal 30 / 3 / 0.3 / 0.03 at 1e-3 / 1e-4 / 1e-5 / 1e-6), `--fast` gives **23 / 8 / 3 / 2** FPs (2.61× faster: 91.2 → 35.0 s; 12×–21× fewer FPs than DIAMOND `--ultra` at 1e-3..1e-5), and on 29,212 distinct reversed Swiss-Prot genes gives **51 / 18 / 8 / 2** FPs (2.67× faster: 105.4 → 39.5 s; cutting strict FPs vs. v0.21.0's 39 / 18 / 14 / 8 and 11×–52× fewer than DIAMOND `--ultra`'s 565 / 280 / 168 / 105); 60,000 shuffled proteins give **31 / 5 / 1 / 0** (nominal 60 / 6 / 0.6 / 0.06), and synthetic 200×20 paralog families give **0** strict FPs@1e-5 across all 4 query sets.
- **Whole-Genome `tblastn` & `tblastx` (GPU & `--fast`):** On GPU, adds strand-symmetric 18 kb / 12 kb overlapping tiling (6 kb overlap guaranteeing 100% full-length coverage up to 2,000 aa: 18/18 genes of 1,386–1,879 aa in both modes and 60/60 genes of 1,000–1,980 aa at full length), exact 6-frame `tblastx` areas, KA `pi_0` MGF backgrounds, and additive multi-scaffold search areas (`TranslatedSubjectSpace`). On `--fast` CPU, upgrades `tblastn` (`orf_span` tracking, 0 contig-order drift) and adds 12 kb / 9 kb subject windowing to `--fast tblastx` (3 kb overlap guaranteeing 100% coverage up to 1,000 aa).
- **Whole-Genome Gains (single-run H100 & 32t CPU timings):** On a 2,000-scaffold draft genome, GPU `tblastn` jumps 86 → **193**@1e-3 (**+124%**) and 50 → **104**@1e-5 (**+108%**) with 0 reversed/shuffled FPs@1e-3. On 2.23 Mb, GPU `tblastn` rises 303 → **337**@1e-3, GPU `tblastx` rises 45 → **47**@1e-5 (175.14 → **142.01 s** on *Synechocystis* 250q; 108.8 → 108.4 s and 111 → 106@0.1 on synthetic 150q), and small `-k` misses 0/12 `tblastx` & `tblastn` chromosome tests. `--fast tblastn` rises 143 → **154**@1e-3 (0.90 s) and `--fast tblastx` jumps 5 → **29**@1e-3 (0.56 s).
- **100% GPU `blastp` / `blastx` Parity & Wave-Split Exactness:** Default GPU `blastp`, `blastx`, and Dev EVE outputs are 100% SHA-256 bit-identical to v0.21.0 across all 6 H100 benchmarks and all 5 null classes, and fixed-size query batching makes streamed multi-block barycenter retrieval bit-exact across arbitrary wave splits.
- **Honest Tradeoffs — `--fast`:** Removing correlated-family registration over-credit slightly lowers 4-CDS mean discovery (0.5534 → 0.5484, still above DIAMOND `--ultra -F 15` 0.5429). Isolated `--fast` peak host RAM (`VmHWM`) rises on 33k reads (1,132.6 → 1,465.8 MB) and *Sulfolobus* (703.4 → 909.5 MB); on multi-hundred-thousand-read batches, DIAMOND `--sensitive` overtakes in wall time.
- **Honest Tradeoffs — Whole-Genome Wall Time, Memory & Rows (single-run timings):** GPU `tblastn` takes more wall time on chromosomes (6.3 → 29.0 s on synthetic 200 kb; 44.6 → 68.2 s on synthetic 2.23 Mb; 52.33 → 147.18 s on real 2.23 Mb) and uses +14–19% more host RAM (7,623 → 9,078 MB H100 suite; 6,952 → 7,938 MB `tblastn` and 7,020 → 8,371 MB `tblastx` isolated L4). Default `-e 10` rows expand on 2.23 Mb (4,612 → 359,126 for 724q; 3,307 → 317,169 for CATH40-500).
- **Honest Tradeoffs — Long Genes, Repeats, Nulls & Symmetry:** On GPU, fixed 6 kb tile overlap guarantees 100% coverage up to 2,000 aa, while a gene >2,000 aa centered on a tile seam is truncated to one shortened single-tile row (remainder not reported; worst-case `50% + 1,000 / L_aa` up to 6,000 aa: 96.5% at 2,150 aa, 93.5% at 2,300 aa, 90.0% at 2,500 aa, 83.3% at 3,000 aa, and 70.0% at 5,000 aa; v0.21.0 aligned whole). On `--fast`, fixed 3 kb window overlap (12 kb / 9 kb stride) guarantees 100% coverage up to 1,000 aa, while genes >1,000 aa centered on a window seam are truncated to one row (worst-case `50% + 500 / L_aa` up to 4,000 aa: 95.5% at 1,100 aa, 86.0% at 1,386 aa, 75.0% at 2,000 aa; 30 of 32 real 1,000–2,000 aa genes retain >=95% coverage vs. 32 of 32 in v0.21.0 `--fast tblastx`, which did not window subjects and returned them whole). Reversed 400q nulls on 2.23 Mb depend on gene order: 14 / 1 / 0 on real *Sulfolobus* order and 35 / 1 / 1 (v0.21.0: 25 / 1 / 1) on the alternative order (nominal 40 / 0.4 / 0.004). Extreme single-chromosome repeat families >300 copies/chr hit the 2,048-window cap at 1,500 copies (v0.21.0 dropped at 300). On H100 200 kb real chr, revcomp symmetry has 2 / 222,565 diffs (v0.21.0: 0 / 4,608; candidate 0 on L4 and 0 / 232,360 on synthetic 200 kb); unsliced 10-vs-724 drift drops 712 → 249 (637 → 0 synthetic).

### Highlights from v0.21.0

- **Streamed Two-Pass Search, GPU Fold Evidence & Interval-Certified MGF (`NATIVE ABI 17`, `ARRAYS ABI 6`):** Streams Pass-2 profile tracebacks and reverse-alignment scoring across bounded device tiles, moves sparse fold-manifold cosine evidence onto CUDA, accelerates MGF root solving via an interval-certified log-convex stencil with exact dense replay on any ambiguous pair, and packs target prefilter records into 7×18-bit packets.
- **Up to 2.25× Faster Non-Encoder Search & -3.1 GB Allocated GPU Memory With TSV-Identical Outputs:** On 10,000q × 558k Swiss-Prot (`-n 2`, 3× warm alternating H100 medians), wall time drops 70.30 → **39.41 s** (**1.78×**, non-encoder 55.55 → **24.66 s**, **2.25×**), host RAM drops 11,067.6 → **7,785.0 MB** (**-3.28 GB**), and allocated GPU memory drops 12.58 → **9.48 GB**. Translated CDS searches run 1.34×–1.65× faster end-to-end (1.58×–1.76× non-encoder) with 1.5–1.6 GB less allocated VRAM, and all 19 paired GPU workloads plus all 4 `--fast` CDS checks are **TSV-identical** to v0.20.0.
- **Single-Kernel GPU Digest Tie-Breaking & Bounded Streamed Multi-Block RAM:** Replaces per-row CPU tie-breaking in barycenter top-256 lookup with one packed `int64` GPU `torch.topk` over cached 128-bit digest ranks, and flushes streamed multi-block deferred barycenters in bounded 4,096-locus disk-spilled waves (cutting 48,000-read 4-block host RAM from 12,484 to **10,859 MB** with 4,537,793 identical rows).
- **Critical OpenMP TSV Writer Bug Fix & Threading Hardening:** Fixes a silent row-loss bug in v0.17.0–v0.20.0 where constrained OpenMP teams (`OMP_THREAD_LIMIT` or `OMP_DYNAMIC=TRUE`) dropped trailing slices during large 12-column TSV writes (now assigns logical slices with checked `fclose`), and serializes reverse-scoring tails on a single worker thread for Numba `workqueue` fallback safety.
- **Honest Limits & Exactness Note:** GPU fold-manifold evidence uses warp-striped FP32 accumulation, which can differ from PyTorch's reduction in the last FP64 bits (≤ 1.8e-15 on ~6.7% of pairs) with zero TSV byte changes across all tested inputs. Peak *reserved* GPU memory on 10k × 558k stays unchanged at 24.14 GB (allocated drops 12.58 → 9.48 GB), Dev EVE host RAM rises slightly (7,245.9 → 7,337.5 MB) while speeding up 121.41 → 116.04 s, and `makedb_5k` stays flat (7.81 → 7.84 s).

### Highlights from v0.20.0

- **Per-Locus Fold-Manifold Seed-Barycenter Retrieval:** Raised all 6 structural superfamily AUC1 scores with zero added decoys (5% frameshift strict non-self 0.2345 → 0.2728, default 0.2693 → 0.3354; 300 bp strict 0.4294 → 0.4594; 150 bp strict 0.1668 → 0.1793; CATH40 `blastx` 0.5732 → 0.5976; CATH40 `blastp` 0.6036 → 0.6114; SCOPe40 0.6379 → 0.6412), with full-length wrong-fold pair counts rising alongside recall and strict 5% frameshift wrong-fold pairs 22 → 23 (default 23 == 23).

### Highlights from v0.19.0

- **Projective Ancestral-Evidence `--fast` Pure-CPU Engine (`libparallax_seqcpu` ABI v8):** 7 projective lines (`FAST_N_SHAPES = 7`), fixed top-128 donor panel (`-k`-invariant), conservative `min(lr1, lr2)` likelihood ratio, 4-CDS discovery 0.5534 (ahead of DIAMOND 2.2.9 `--ultra -F 15` 0.5429 and MMseqs2 0.4901), all 6 structural superfamily AUC1s ahead of DIAMOND `--ultra` and MMseqs2 (see F1 comparison below) with 0 strict decoys@1e-5, matched-558,661-protein 33,333-read lead (13,077 vs. 12,589 DIAMOND `--ultra -F 15` at 2.88× less RAM), and tandem-repeat FPs cut 307/198/132 → 4/1/0.
- **Matrix-Only Karlin–Altschul Stationary `pi_0` Local 3Di Compositional Bias (`libparallax_arrays` ABI v5):** Exact `mu_0 = -0.613987`, `alpha_0 = 1.0`, half-width `round(2 * exp(H(pi_0))) = 23` directly from `MAT3DI_NATS`, improving 9 of 10 GPU benchmarks (1 tie) with fewer full-length decoys and 100% SHA-256 backward compatibility on pre-v0.19 `.pxdb` indexes.

### Highlights from v0.18.0

- **Zero-Knob Aligned-Footprint 3Di Profile Refinement (`-n 2` default, `-n 1` single-pass):** Default `blastp` and `blastx` refine query 3Di profiles over aligned Pass-1 homolog footprints using Henikoff (1994) AA sequence weights, MGF-calibrated Bayesian log-odds mixing (`beta = LAM_3DI_JOINT = 0.4127`), posterior-mode state selection, per-locus isolation, and full 2-round Bonferroni charging (`min(2*E1, max(2*E2, g_floor))`).
- **2.4×–3.9× Faster DNA Encoding & Lower VRAM on All 13 GPU Workloads:** Whole-frame shadow-ORF pruning, long-target SM-occupancy fix, zero-copy aliased fused-QKV weights, and a 1.5 GiB CUDA traceback scratch cap cut peak allocated VRAM by 0.55–6.13 GB across every workload (≤ 12.58 GB even on 80 GB H100).
- **Bit-Exact GPU Box-Column Traceback & Full-Size Invariance (`NATIVE_ABI_VERSION = 16`):** Warp-parallel CUDA box-column traceback matches CPU IEEE-754 Gotoh bit-for-bit; full-size 68,706-target CATH40 and 30,178-target SCOPe40 runs (including 7,541-query 4.96 Mnt streamed `blastx`) show 0 gained / 0 lost at E ≤ 1e-3 across 1-block vs. 4-block and 0 gained / 0 lost / 0 E-value changes at E ≤ 1e-3 under full target-row permutation.

### Highlights from v0.17.0 & v0.16.0

- **1.87× Faster Large-Scale GPU Search & Fejer–Bartlett `tau_LR` (v0.17.0):** Transposed-wavefront FP32 CUDA Gotoh, fused-QKV attention, L2-tiled prefiltering, Andrews AR(1) plug-in Fejer–Bartlett long-run variance (`tau_LR`), and global multi-block merging cut 10k × 558k wall time 1.87× and tandem-repeat FPs from 265 to 1.
- **Universal PQ-64 Fold-Manifold Whitening & 2-Level Checkpoint Traceback (v0.16.0):** Fisher–Rao midpoint whitener (`univ_pq_fr_v12.npz`), 3-channel harmonic corroboration, Griewank sub-linear checkpoint traceback (22× less memory on Titin-scale alignments), and RVQ-aware Gotoh gene-span bound.

## Benchmarks at a Glance

![PARALLAX v0.16.0 Master Benchmarks](figures/fig_master_benchmarks_v0160.png)

Default PARALLAX v0.21.0 vs. v0.20.0 ran on 1× NVIDIA H100 80GB (3× warm alternating medians); `PARALLAX --fast` v0.21.0 is 100% SHA-256 bit-identical to v0.20.0 and v0.19.0. All paired v0.21.0 receipts are recorded in [benchmarks/v0210_paired_summary.json](benchmarks/v0210_paired_summary.json) (prior v0.19.0 `--fast` and v0.16.0 cross-incumbent tables below are retained for comparison).

### Default Structural Mode: Same-Container Warm Alternating H100 Comparison (v0.20.0 vs. v0.21.0)

*3× alternating interleaved warm-cache medians (`old, new, new, old, old, new`) on 1× NVIDIA H100 80GB after explicit OS page-cache warmup ([benchmarks/v0210_paired_summary.json](benchmarks/v0210_paired_summary.json)). All 18 H100 search outputs (17 main/strict + Dev EVE) are TSV-identical between v0.20.0 and v0.21.0. Short-read and frameshift CATH40 rows report strict non-self SF AUC1 and F1@1e-3 first, with default values in parentheses.*

| Benchmark (1× NVIDIA H100 80GB, warm 3× median) | v0.20.0 Wall / VRAM | **v0.21.0 Wall / VRAM** | Speedup (Non-Enc) | v0.20.0 SF / F1@1e-3 (or Hits@1e-5) | **v0.21.0 SF / F1@1e-3 (or Hits@1e-5)** |
|---|---:|---:|---:|---:|---:|
| **10,000q `blastp` vs. 558k Swiss-Prot** | 70.30 s / 12.58 GB | **39.41 s / 9.48 GB** | **1.78× (2.25×)** | 142.3 q/s | **253.7 q/s** |
| **10,000q `blastp` (`-n 1`) vs. 558k Swiss-Prot** | 35.55 s / 12.58 GB | **28.20 s / 9.48 GB** | **1.26× (1.53×)** | 281.3 q/s | **354.6 q/s** |
| **SCOPe40 2.08 `blastp`** (1,000q → 22,422t) | 3.23 s / 7.21 GB | **2.09 s / 7.21 GB** | **1.54× (1.95×)** | 0.6412 / 0.9248 | **0.6412 / 0.9248** |
| **CATH40 `blastp`** (1,000q → 68,706t) | 3.10 s / 7.07 GB | **1.99 s / 7.07 GB** | **1.56× (1.94×)** | 0.6114 / 0.9246 | **0.6114 / 0.9246** |
| **CATH40 `blastx` Full** (1,000q) | 9.13 s / 7.00 GB | **6.05 s / 7.00 GB** | **1.51× (1.80×)** | 0.5976 / 0.9253 | **0.5976 / 0.9253** |
| **CATH40 `blastx` 300 bp** (1,000q) | 6.39 s / 4.99 GB | **5.02 s / 4.99 GB** | **1.27× (1.67×)** | 0.4594 / 0.8603 *(0.4763 / 0.8664)* | **0.4594 / 0.8603** *(0.4763 / 0.8664)* |
| **CATH40 `blastx` 150 bp** (1,000q) | 3.79 s / 5.05 GB | **3.08 s / 3.74 GB** | **1.23× (1.47×)** | 0.1793 / 0.5931 *(0.2219 / 0.5964)* | **0.1793 / 0.5931** *(0.2219 / 0.5964)* |
| **CATH40 `blastx` ONT 5% fs** (500q) | 4.96 s / 7.24 GB | **4.29 s / 7.24 GB** | **1.16× (1.40×)** | 0.2728 / 0.6940 *(0.3354 / 0.7367)* | **0.2728 / 0.6940** *(0.3354 / 0.7367)* |
| ***Sulfolobus* CDS vs. 558k** (2,317q) | 68.17 s / 11.45 GB | **41.24 s / 9.83 GB** | **1.65× (1.76×)** | 1,569 (0.6772) | **1,569 (0.6772)** |
| ***Synechocystis* 300 bp vs. 558k** (1,000q) | 11.90 s / 10.46 GB | **8.69 s / 8.90 GB** | **1.37× (1.58×)** | 548 (0.5480) | **548 (0.5480)** |
| ***Synechocystis* 5% fs vs. 558k** (1,000q) | 34.79 s / 10.52 GB | **25.96 s / 9.00 GB** | **1.34× (1.62×)** | 541 (0.5410) | **541 (0.5410)** |
| ***M. pneumoniae* Code 4 vs. 558k** (724q) | 26.64 s / 10.85 GB | **16.82 s / 9.20 GB** | **1.58× (1.72×)** | 433 (0.5981) | **433 (0.5981)** |
| **Dev EVE Contigs** (1,500q → 4,542t) | 121.41 s / 7.48 GB | **116.04 s / 7.47 GB** | **1.05× (1.25×)** | 0.2578 / 0.1867 / 5 FP | **0.2578 / 0.1867 / 5 FP** |
| **5,000-Protein `makedb`** | 7.81 s / 7.08 GB | **7.84 s / 7.07 GB** | 1.00× | 640.4 seq/s | **638.1 seq/s** |
| **10k Host RAM (`VmHWM`)** | 11,067.6 MB | **7,785.0 MB** | **-29.7%** | — | **-3,282.6 MB** |
| **Suite Peak Host RAM (`VmHWM`)** | 11,067.6 MB | **8,146.5 MB** | **-26.4%** | — | **-2,921.1 MB** |

### Fast CPU Mode (`--fast`) 32-Thread CPU Comparison (558k Swiss-Prot, Zero GPU)

*Paired `PARALLAX v0.22.0 --fast` and `v0.21.0 --fast` rows are 3× warm alternating medians in isolated fresh subprocesses on the same 32-core host (`-e 10 -k 500`, reporting isolated peak `VmHWM` across the 4 tasks; [benchmarks/v0220_paired_summary.json](benchmarks/v0220_paired_summary.json)). Historical `DIAMOND 2.2.9` and `MMseqs2` 4-CDS rows come from the earlier 32-core campaign (`-e 1e-3 -k 500`, mean RAM).*

| Method (32t CPU) | Sulfolobus wall (s) | Sulfolobus disc | Synech. 300bp wall (s) | Synech. 300bp disc | Synech. 5% fs wall (s) | Synech. 5% fs disc | M. pneum. C4 wall (s) | M. pneum. C4 disc | Mean wall (s) | Peak RAM (MB) | Mean disc@1e-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PARALLAX v0.22.0 --fast (32t CPU)** | **6.78** | **0.6034** | **1.87** | **0.5350** | **4.21** | **0.5080** | **3.88** | **0.5470** | **4.18** | **909.5** | **0.5484** |
| PARALLAX v0.21.0 --fast (32t CPU, paired) | 14.36 | 0.6016 | 4.48 | 0.5310 | 7.96 | 0.5190 | 7.22 | 0.5622 | 8.51 | 703.4 | 0.5534 |
| DIAMOND 2.2.9 `--fast` | 2.44 | 0.4027 | 1.91 | 0.3260 | 2.17 | 0.1950 | 2.48 | 0.3854 | 2.25 | 760.5 | 0.3273 |
| DIAMOND 2.2.9 `--sensitive` | 13.74 | 0.5783 | 11.01 | 0.5050 | 11.22 | 0.3070 | 11.88 | 0.5359 | 11.96 | 817.5 | 0.4815 |
| MMseqs2 `-s 7.5` (`lcl\|` restored) | 15.61 | 0.5844 | 6.90 | 0.5170 | 15.93 | 0.3230 | 11.11 | 0.5359 | 12.39 | 2922.4 | 0.4901 |
| DIAMOND 2.2.9 `--sensitive -F 15` | 16.07 | 0.5939 | 11.10 | 0.5110 | 14.24 | 0.4620 | 14.35 | 0.5470 | 13.94 | 822.6 | 0.5285 |
| DIAMOND 2.2.9 `--ultra-sensitive` | 44.48 | 0.5874 | 26.10 | 0.5150 | 34.18 | 0.3080 | 35.88 | 0.5442 | 35.16 | 2205.9 | 0.4887 |
| DIAMOND 2.2.9 `--ultra -F 15` | 95.47 | 0.6098 | 39.65 | 0.5200 | 66.08 | 0.4810 | 64.16 | 0.5608 | 66.34 | 2232.0 | 0.5429 |

*Paired 33,333-read 150-nt stress on the exact same 558,661 Swiss-Prot proteins (3× warm alternating 32t medians, same container): `PARALLAX v0.22.0 --fast` finds **10,315** reads@1e-5 in **11.78 s** (1,465.8 MB isolated `VmHWM`), `PARALLAX v0.21.0 --fast` finds 10,264 reads in 63.74 s (1,132.6 MB), `DIAMOND 2.1.3 --ultra-sensitive -F 15` finds 9,609 reads in 50.78 s, and `DIAMOND 2.1.3 --sensitive` finds 8,710 reads in 15.35 s.*

#### Fast CPU Mode (`--fast`): Paired Structural Benchmark (32t CPU, Zero GPU, 0 Strict Decoys@1e-5)

| Structural Benchmark (32t CPU, 3× warm median) | v0.21.0 Wall / RAM | **v0.22.0 Wall / RAM** | v0.21.0 SF / F1@1e-3 | **v0.22.0 SF / F1@1e-3** | DIAMOND `--ultra -F 15` F1 |
|---|---:|---:|---:|---:|---:|
| **SCOPe40 2.08 `blastp`** (1,000q → 22,422t) | 0.95 s / 153.6 MB | **0.88 s / 199.5 MB** | 0.2157 / 0.8335 | **0.2176 / 0.8483** | 0.8448 |
| **CATH40 `blastp`** (1,000q → 68,706t) | 1.04 s / 175.8 MB | **0.93 s / 214.3 MB** | 0.2263 / 0.8202 | **0.2350 / 0.8470** | 0.8438 |
| **CATH40 `blastx` Full** (1,000q) | 1.54 s / 199.5 MB | **1.13 s / 255.1 MB** | 0.2294 / 0.8318 | **0.2321 / 0.8568** | 0.8514 |
| **CATH40 `blastx` 300 bp** (1,000q) | 1.34 s / 181.5 MB | **0.87 s / 175.8 MB** | 0.1868 / 0.7735 | **0.1883 / 0.8035** | 0.8028 |
| **CATH40 `blastx` 150 bp** (1,000q) | 1.40 s / 176.2 MB | **0.65 s / 156.9 MB** | 0.0952 / 0.5044 | **0.0969 / 0.5556** | 0.5583 |
| **CATH40 `blastx` ONT 5% fs** (500q) | 1.04 s / 166.0 MB | **0.95 s / 237.6 MB** | 0.1070 / 0.6675 | **0.1107 / 0.6889** | 0.5841 |

#### Whole-Genome `tblastn` & `tblastx` Comparison (v0.21.0 vs. v0.22.0)

| Whole-Genome Benchmark (Queries Found @ 0.1 / 1e-3 / 1e-5) | v0.21.0 Hits (Wall) | **v0.22.0 Hits (Wall)** | Null Control (0.1 / 1e-3 / 1e-5) |
|---|---:|---:|---:|
| **GPU `tblastn`: *M. pneum.* 724q → 2,000-scaffold draft** (H100) | 145 / 86 / 50 (16.79 s) | **362 / 193 / 104** (22.47 s) | Rev 400q: **8 / 0 / 0**; Shuf: **4 / 0 / 0** |
| **GPU `tblastn`: *M. pneum.* 724q → 2.23 Mb chr** (H100) | 320 / 303 / 265 (52.33 s) | **452 / 337 / 267** (147.18 s) | Rev 400q: **14 / 1 / 0** |
| **GPU `tblastn`: CATH40-500 → 2.23 Mb chr** (H100) | 244 / 231 / 167 (47.64 s) | **359 / 232 / 169** (122.49 s) | — |
| **GPU `tblastx`: *Syn.* 5% fs 250q → 2.23 Mb chr** (H100) | 83 / 58 / 45 (175.14 s) | **88 / 57 / 47** (142.01 s) | Rev 250q (10 kb): **0 / 0 / 0** |
| **`--fast tblastn`: *M. pneum.* 724q → 2.23 Mb chr** (32t CPU) | 190 / 143 / 132 (1.05 s) | **233 / 154 / 139** (0.90 s) | Contig-order diffs: **0** |
| **`--fast tblastx`: *Syn.* 5% fs 250q → 2.23 Mb chr** (32t CPU) | 8 / 5 / 5 (1.34 s) | **34 / 29 / 26** (0.56 s) | 60 kb revcomp diffs: **0** |

### Default Structural Mode: Independent Open Benchmark (9 Datasets + SCOPe40 2.08)

| Benchmark | Metric | Best Incumbent | PARALLAX v0.15.1 | **PARALLAX v0.16.0** | Delta vs. Best Incumbent |
|---|---|---:|---:|---:|---:|
| **SCOPe40 2.08 `blastp`** (1,000q → 22,422t) | SF AUC1 / Decoys 1e-3 / 1e-5 | Foldseek-ProstT5 GPU: 0.5833 / 64 / — | 0.5905 / 3 / 0 | **0.6244 / 3 / 0** | +0.0411 |
| **CATH40 `blastp`** (1,000q → 68,706t) | SF AUC1 / F1@1e-3 / Decoys | Foldseek-ProstT5 GPU: 0.5313 / 0.9221 / 86 | 0.5512 / 0.9145 / 9 | **0.5908 / 0.9246 / 10** | +0.0595 |
| **CATH40 `blastx` Full** (1,000q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.2254 / 0.8514 / 11 | 0.5192 / 0.9168 / 8 | **0.5531 / 0.9251 / 10** | +0.3277 |
| **CATH40 `blastx` 300 bp** (1,000q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.1802 / 0.8028 / 5 | 0.3660 / 0.8516 / 1 | **0.3930 / 0.8594 / 1** | +0.2128 |
| **CATH40 `blastx` 150 bp** (1,000q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.0905 / 0.5583 / 0 | 0.1397 / 0.5823 / 0 | **0.1473 / 0.5714 / 0** | +0.0568 |
| **CATH40 `blastx` ONT 5% fs** (500q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.0896 / 0.5841 / 1 | 0.1982 / 0.6999 / 0 | **0.1977 / 0.6949 / 0** | +0.1081 |
| **CATH40 5-Task Mean** | Mean SF AUC1 | Per-task best: 0.2234 *(DIAMOND `--ultra`: 0.1473)* | 0.3549 | **0.3764** | +0.1530 |
| ***Sulfolobus* CDS vs. 558k Swiss-Prot** (2,317q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.6098 / 0.8844 | 0.6754 / 0.8967 | **0.6741 / 0.8970** | +0.0643 |
| ***Synechocystis* 300 bp vs. 558k** (1,000q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.5200 / 0.9285 | 0.5450 / 0.9223 | **0.5420 / 0.9228** | +0.0220 |
| ***Synechocystis* 5% fs vs. 558k** (1,000q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.4810 / 0.8265 | 0.5460 / 0.8024 | **0.5430 / 0.8038** | +0.0620 |
| ***M. pneumoniae* Code 4 vs. 558k** (724q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.5608 / 0.8724 | 0.5967 / 0.8633 | **0.5953 / 0.8631** | +0.0345 |
| **Real Unseen CDS 4-Task Mean** | Mean Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.5429 / 0.8780 | 0.5908 / 0.8712 | **0.5886 / 0.8717** | +0.0457 |

### Default Structural Mode: Matched 3-Repeat CDS Speed, Host RAM & Solo-GPU VRAM (558k Swiss-Prot)

| Dataset | PARALLAX v0.15.1 (Matched H100) | **PARALLAX v0.16.0 (Wall / RAM / VRAM)** | Delta vs. v0.15.1 |
|---|---:|---:|---:|
| **Sulfolobus CDS** | 50.80 s / 6,158 MB / 8,225 MB | **56.73 s / 6,579 MB / 8,261 MB** | +11.7% wall / +6.8% RAM |
| **Synechocystis 300 bp** | 11.89 s / 5,823 MB / 5,599 MB | **13.28 s / 5,940 MB / 7,462 MB** | +11.7% wall / +2.0% RAM |
| **Synechocystis 5% fs** | 26.78 s / 6,005 MB / 8,161 MB | **29.86 s / 6,171 MB / 8,199 MB** | +11.5% wall / +2.8% RAM |
| **M. pneumoniae Code 4** | 23.60 s / 5,951 MB / 8,345 MB | **25.97 s / 6,094 MB / 8,378 MB** | +10.0% wall / +2.4% RAM |
| **4-Task Mean** | 28.22 s / 5,984 MB / 7,582 MB | **31.46 s / 6,196 MB / 8,075 MB** | +11.5% wall / +3.5% RAM |
| **CATH40 CLI (`blastp`, 1,000q)** | 8.09 s / 5,691 MB / 3,544 MB | **8.54 s / 5,809 MB / 3,610 MB** | +5.6% wall / +2.1% RAM |

*Matched 3-repeat interleaved medians on one NVIDIA H100 80GB HBM3 GPU (`MALLOC_ARENA_MAX=4`); +11.5% `blastx` wall cost reflects enabling dense PQ-64 retrieval & 3-channel Fold-Manifold scoring by default.*

### Internal Dev & Held-Out Fold Panel (Default Structural Mode)

| Benchmark | Metric | Best Incumbent | PARALLAX v0.15.1 | **PARALLAX v0.16.0** |
|---|---|---:|---:|---:|
| **Dev SCOPe40 `blastx`** (2,000q → 23,352t) | Fam / SF / Fold / Decoys 1e-3 | DIAMOND `-F 15`: 0.420 / 0.205 / 0.0003 / 7 | 0.7983 / 0.5804 / 0.0649 / 13 | **0.8046 / 0.5885 / 0.0680 / 13** |
| **Blind-1 `blastx`** (1,000q → 6,658t, 251 folds) | Fam / SF / Fold / Decoys 1e-3 | DIAMOND `-F 15`: 0.432 / 0.220 / 0.0006 / 7 | 0.8404 / 0.6532 / 0.0940 / 0 | **0.8511 / 0.6655 / 0.0977 / 1** |
| **Blind-1 `blastp`** (1,000q → 6,658t, 251 folds) | Fam / SF / Fold / Decoys 1e-3 | Foldseek GPU: 0.856 / 0.672 / 0.091 / 30 | 0.8706 / 0.6904 / 0.1195 / 2 | **0.8879 / 0.7172 / 0.1426 / 4** |
| **Dev 150 bp / 300 bp** | Top-1 SF / F1@1e-3 (150 bp) | DIAMOND `-F 15`: 0.575 / 0.595 | 0.6893 / 0.6438 | **0.6947 / 0.6370** *(300 bp: 0.9103 / 0.8810)* |
| **Blind-1 150 bp** | Top-1 SF / F1@1e-3 / Prec | NCBI `blastx`: 0.620 / 0.652 / 0.998 | 0.7251 / 0.6864 / 1.0000 | **0.7209 / 0.6755 / 1.0000** |
| **Dev Long 0.5% / 2% / 5% indel** | Non-Self SF (per-domain) | DIAMOND `-F 15`: 0.725 / 0.593 / 0.352 | 0.7983 / 0.7050 / 0.4783 | **0.7950 / 0.7017 / 0.4717** |
| **Blind-1 Long 2.0% indel** | Non-Self SF / Cov / FP | DIAMOND `-F 15`: 0.602 / 0.993 / 0.000 | 0.6950 / 0.9967 / 0.0000 | **0.6800 / 0.9998 / 0.0000** |
| **Dev Pure Viral Fossils (EVEs)** | AUPRC / Rec@1e-5 / FP per Mb / Cov | DIAMOND `-F 15`: 0.9998 / 0.987 / 0.000 / 0.968 | 0.9979 / 1.0000 / 0.7018 / 0.9826 | **0.9979 / 0.9867 / 0.5614** / 0.9824 |
| **Blind-2 Chr III Pure EVEs** | AUPRC / Rec@1e-5 / FP per Mb / Cov | DIAMOND `-F 15`: 0.8800 / 0.840 / 0.000 / 0.818 | 0.9154 / 0.8400 / 0.0000 / 0.9767 | **0.9115 / 0.8400 / 0.0000** / 0.9767 |
| **Blind-3 *S. pombe*** (1,000 genes, excl. self) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.630 / 0.762 | 0.6380 / 0.7730 | **0.6370** / 0.7727 *(558k Swiss-Prot)* |
| **Blind-4 Viral Genomes** (500 genomes) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.806 / 0.835 | 0.8160 / 0.8376 | **0.8120** / 0.8404 *(558k Swiss-Prot)* |
| **10,000q Scale Throughput** (558k Swiss-Prot) | Queries / s | MMseqs2 `-s 7.5`: 232.9 | 121.4 *(82.4 s)* | **98.8** *(101.2 s; v0.17.0: 1.87× warm speedup vs. v0.16.1 in table above)* |

### Null Calibration & Invariance Summary (v0.16.0)

| Null / Invariance Test | PARALLAX v0.15.1 | **PARALLAX v0.16.0** |
|---|---:|---:|
| **Role-swap cath40 vs rev-sprot 2k blastp** (E ≤ 0.1 / 1e-3 / 1e-5) | 96 / 5 / 1 *(1.01×)* | **95 / 6 / 1** *(fast: 94 / 0 / 0)* |
| **Role-swap cath40 vs rev-sprot 2k blastx** (E ≤ 0.1 / 1e-3 / 1e-5) | 89 / 4 / 0 *(0.94×)* | **86 / 5 / 0** *(fast: 106 / 2 / 0)* |
| **Forward rev-sprot 2k vs cath34k blastp** (E ≤ 0.1 / 1e-3 / 1e-5) | 43 / 1 / 0 *(0.23×)* | **40 / 2 / 0** *(fast: 184 / 0 / 0)* |
| **Forward rev-sprot 2k vs cath34k blastx** (E ≤ 0.1 / 1e-3 / 1e-5) | 58 / 2 / 0 *(0.30×)* | **56 / 2 / 0** *(fast: 193 / 0 / 0)* |
| **Structureless dinuc 2k 5k / 558k / 558k x 2 blocks** (E ≤ 1e-3) | 0 / 0 / 0 *(18 / 8 / 3 @ 0.1)* | **0 / 0 / 0** *(7 / 5 / 2 @ 0.1; fast all 4 scales: 0)* |
| **Structureless lowcomp 1k 5k / 558k / 558k x 2 blocks** (E ≤ 0.1) | 0 / 0 / 0 | **0 / 0 / 0** *(fast: 0 / 10 / 10 at 0.1; 0 / 0 / 0 at 1e-3)* |
| **5,000q Adversarial Null vs. Dev 11,676t** (E ≤ 0.1 / 1e-3 / 1e-5) | 38 / 1 / 0 *(0.76%)* | **25 / 0 / 0** *(0.50%)* |
| **10 Matched Standard Nulls vs. Dev 11,676t** (E ≤ 0.1 min / max / 1e-5) | 10 / 32 / 0 *(0.11–0.34×)* | **9 / 30 / 0** *(0.09–0.32×)* |
| **Human Intergenic DNA vs. 5k CATH40** (E ≤ 1e-3 / 1e-5) | 30 / 16 | **28 / 16** *(0.1: 58)* |
| **Long Queries ≥1,000 AA (400q) & Tiny 100t DB (2,000q)** (E ≤ 0.1) | 42 / 76 | **39 / 50** *(0 at E ≤ 1e-5)* |
| **Target-shuffle / Query-shuffle / RevComp / CPU-CUDA DP** (flips) | 0 / 0 / 0 / 0 | **0 / 0 / 0 / 0** *(v0.17.0 multi-block: 480/480 & Jaccard 1.0000 fixed-encoding; re-indexed 45k-AA GPU bp Jaccard 1.000 [3 drifts], bx_mc Jaccard 0.989 [4 drifts])* |

---

## Installation & Quick Start

Precompiled PyPI wheels ship portable C++ (`libparallax_fast`, `libparallax_arrays`, and runtime-CPUID `libparallax_seqcpu`; OpenMP multi-core on Linux) plus multi-arch CUDA kernels (`sm_75`–`sm_90`) on Linux `x86_64`.

```bash
pip install parallax-align

# Optional: download prebuilt Swiss-Prot 2026_04 index (skip 23-min GPU indexing!)
parallax download-db --list
parallax download-db swissprot           # 761 MB full ProstT5 index (works for BOTH default & --fast)
parallax download-db swissprot --fast    # 117 MB compact sequence-only index (for --fast CPU mode)
```

### Command-Line Interface

```bash
# Fast CPU mode (--fast): zero GPU, zero torch/transformers import, native frameshifts!
parallax makedb --fast -i targets.faa -d targets_fast.pxdb
parallax blastx --fast -d targets.pxdb -q reads.fastq.gz -o hits.tsv.gz --threads 16
parallax blastp --fast -d targets.pxdb -q query_proteins.faa -o hits_bp.tsv --threads 16
parallax tblastn --fast -q query_proteins.faa -s contigs.fna -o hits_tn.tsv --threads 16
parallax tblastx --fast -q query_contigs.fna -s subject_contigs.fna -o hits_tx.tsv --threads 16

# Default full structural ProstT5 mode (GPU or CPU):
parallax makedb -i targets.faa -d targets.pxdb [--block-aa 250000000] [--resume] [--threads 16]
parallax blastx -d targets.pxdb -q reads.fastq.gz -o hits.tsv.gz [--genetic-code 1] [--max-hsps 1] [-n 2]
parallax blastp -d targets.pxdb -q query_proteins.faa -o hits_blastp.tsv [-n 2]
parallax tblastn -q query_proteins.faa -s contigs.fna -o hits_tblastn.tsv [--genetic-code 1]
parallax tblastx -q query_contigs.fna -s subject_contigs.fna -o hits_tblastx.tsv [--genetic-code 1]
```

### Python API

```python
import parallax
from parallax.fast_cpu import fast_search, makedb_aa_only

# Prebuilt database download (zero torch/transformers import)
db_path = parallax.download_db("swissprot")

# Fast CPU search (reuses full .pxdb directly!)
fast_search("reads.fna", db_path, out_tsv="hits_fast.tsv", mode="blastx")

# Full structural ProstT5 search
idx = parallax.index("targets.faa", "targets.pxdb")
hits = parallax.search("reads.fna", idx, out_tsv="hits.tsv", genetic_code=1)
```

---

## Method Overview

1. **Structural–Evolutionary Mode (`esm3di.py`, `dp.py`, `prefilter.py`, `evalue.py`):** Frozen ProstT5-24L (group-32 `int8`, bitwise-verified bfloat16 T5 + `rms1024`) emits soft-3Di profiles, 3-bit confidence, and 2 B/res RVQ PSSMs into block-sharded mmap `.pxdb` stores (5 B/res + 64 B/target PQ-64), with Karlin–Altschul stationary `pi_0` local 3Di compositional bias (`libparallax_arrays` ABI v5), IEEE-754 float32 frameshift DP, aligned-footprint 3Di profile refinement (`-n 2`) with per-locus whitened Fold-Manifold seed-barycenter retrieval (`2 × SPARSE_TOP_K = 256` neighbors via asymmetric PQ-LUT), and 3-layer MGF + reverse-target E-values.
2. **Fast CPU Mode (`fast_cpu.py`, `csrc/parallax_seqcpu.cpp`, ABI v11):** Runs a fused 7-projective-line spaced-seed prefilter (`FAST_N_SHAPES = 7`) with a query-length adaptive weak-anchor reserve (retiring the fixed top-128 cap in direct search), banded ±48-AA frameshift Gotoh DP (`FAST_GO = 11`, `FAST_GE = 1`, `FAST_FS = 11`), runtime CPUID AVX2 striped SW (bit-identical scalar fallback), and leave-target-out posterior evidence with coherent paralog-family null accounting calibrated in `alp_fast_b62.json` (`sequence_b62_joint_renewal`).
3. **Prebuilt Databases (`_download_db.py`):** Stdlib-only downloader supporting GitHub Releases and future multi-part Hugging Face Hub archives, enforcing streaming SHA-256 verification, HTTP Range resume, strict pre-extraction path-traversal / symlink / hardlink rejection, and atomic directory promotion.

<details>
<summary>Fixed Algorithmic Constants Audit (Open Empirical Constants)</summary>

- **Default ProstT5 mode (1 open sensitive constant; 3 legacy constants retired in v0.17.0–v0.19.0):** In v0.19.0, the 3Di composition-bias floor (−0.60 / 0.95 / 20) was replaced by the Karlin–Altschul stationary equilibrium mean `mu_0 = -0.613987`, flat scaling `alpha_0 = 1.0`, and half-width `round(2 * exp(H(pi_0))) = 23` (twice the effective number of 3Di states, where the chosen **window multiplier `2.0`** is open and sensitive: 0.5×/1×/2× sweep moves role-swap false queries@0.1 from 65 to 94 to 121 and CATH40 `blastp` AUC1 from 0.5929 to 0.6041 to 0.6091). The AA Bartlett hinge (2.05 nats) and repeat scale/lag (14.0 / 8) were replaced in v0.17.0 by the Andrews AR(1) plug-in bandwidth Fejer–Bartlett long-run variance (`tau_LR`), and `same_gene_span` (15,000 nt) was replaced in v0.16.0 by the RVQ-aware Gotoh positivity bound (`gotoh_nt_per_target_aa`). `univ_pq_fr_v12.npz`, `c_cal = 0.6901`, and `w_3di_max = 0.7212` are calibration-derived (`dev_sprot50k`, zero-leakage filtered). Surviving fixed default retrieval, prefilter, and iterative-profile constants: `SPARSE_TOP_K = 128`, `blastp` dense cap 256, sub-window and Pass-2 seed-barycenter retrieval budgets `2 × SPARSE_TOP_K` (256; sub-window floor 8), ungapped prefilter minimum score `4.2` (`MIN_UNGAPPED_SCORE`), ungapped X-drop `5.5` (`engine.py`), prefilter screening parameters `2.8`, `60`, `180`, `0.65`, `2.0`, `3`, `9` (`prefilter.py`), iterative profile working seed cutoff `max(1e-3, E_inc)` and working cap `k = 500` (`modes.py`/`engine.py`), `MAX_PROFILE_SEEDS = 32`, seed bounding-box padding of 8 AA (24 nt on `blastx` queries), 50% duplicate-seed overlap rule (`_iterative.py`), swapped GPU `tblastn`/`tblastx` distinct-chromosome ranking window limits (`max(16*k, 2048)` in `engine.py`, `max(8*k, 4096)` in `modes.py` for `tblastn`, and `max(24*k, min(targets, 2048))` in `modes.py` for `tblastx`), and the 1.5 GiB CUDA traceback scratch cap (`dp.py`). `LAM_3DI_JOINT = 0.4127` is derived analytically from `BLOSUM62_NATS` and `MAT3DI_NATS` under `AA_BG_PROBS` and uniform 20-state 3Di reference background.
- **Fast CPU mode (`--fast`, 2 open sensitive constants + `FAST_N_SHAPES = 7`; `FAST_TOP_K = 128` retired in direct search and retained as the reserve for swapped `fast_tblastn` only):** Open sensitive `--fast` constants: (1) ungapped prefilter threshold **`FAST_MIN_UNGAP = 31`** and (2) BLOSUM62 affine gap/frameshift costs **`FAST_GO = 11`, `FAST_GE = 1`, `FAST_FS = 11`** (stop −4), alongside the 7 projective lines **`FAST_N_SHAPES = 7`** and swapped `fast_tblastn` reserve **`FAST_TOP_K = 128`** (the unaligned-residue seed penalty is derived directly from data in `fast_cpu.py`, not tuned). `alp_fast_b62.json` is calibration-derived under `"method": "sequence_b62_joint_renewal"` (and raises `ValueError` on legacy v0.18–v0.21 custom `cal` dicts). Surviving flat/structural `--fast` constants: X-drop 16 (flat), half-band 48, and DNA overlapping windows 12,000 nt / 9,000 nt stride (GPU whole-genome `tblastn`/`tblastx` tiles at 18,000 nt / 12,000 nt stride).
- **Total open sensitive empirical constants across all modes:** 3 (`3Di comp_bias window multiplier = 2.0`, `FAST_MIN_UNGAP = 31`, and `--fast` gap/frameshift costs `11/1/11`, alongside `FAST_N_SHAPES = 7` and swapped `fast_tblastn` `FAST_TOP_K = 128`).

</details>

---

## Known Limitations & Honest Tradeoffs

- **Fast CPU vs. Full Structural Mode:** `--fast` is sequence-only (BLOSUM62 + projective posterior evidence). It beats DIAMOND `--ultra -F 15` on 4-CDS discovery (0.5484 vs. 0.5429), all 6 structural superfamily AUC1s, and 5 of 6 structural F1@1e-3 suites (trailing by 0.27 pp on 150 bp: 0.5556 vs. 0.5583); for deep twilight-zone structural homology (CATH40 `blastp` 0.6114, SCOPe40 0.6412), use default ProstT5 mode.
- **Fast CPU E-Value Semantics & Throughput Scope:** `--fast` E-values are database-relative (leave-target-out posterior evidence over the query's adaptive donor panel, strictly invariant to `-k` across `-k 10..2000` with 0 strict FPs@1e-5 on 200×20 correlated paralog families). On 33,333 simulated 150-nt reads against 558,661 Swiss-Prot proteins, `--fast` runs in **11.78 s** (1,465.8 MB isolated `VmHWM`, **10,315** reads@1e-5) vs. `DIAMOND 2.1.3 --ultra -F 15` (50.78 s, 9,609 reads) and `DIAMOND 2.1.3 --sensitive` (15.35 s, 8,710 reads); on larger multi-hundred-thousand-read sets, DIAMOND `--sensitive` overtakes in wall time.
- **Pre-v0.19 `.pxdb` Open-Time `t_bias` Recomputation:** Opening an untouched pre-v0.19 `.pxdb` index (including the downloadable Swiss-Prot index) transparently recomputes `t_bias` in memory on open (~0.3 s at 32 threads / ~2.3 s at 4 threads) for 100% SHA-256 bit-exact parity; re-running `parallax makedb` writes `t_bias_model = "ka_pi0_v1"` to disk and avoids open-time recomputation.
- **Fast CPU Platform & Option Scope:** On Linux, `--fast` uses OpenMP multi-threading; on macOS, `--fast` runs single-threaded. `--max-hsps` and `--resume` apply to default mode only, and `tblastn`/`tblastx --fast` emit one best HSP per pair. Custom `cal` dicts passed to `fast_search` must carry `"method": "sequence_b62_joint_renewal"` (legacy v0.18–v0.21 calibration dicts raise `ValueError`).
- **Fast CPU Contigs, Memory & Repeats:** Query streaming bounds RAM across records (not within one giant chromosome), `-k` caps hits per query record, DNA queries and `--fast tblastx` subjects > 12 kb window at 12 kb / 9 kb stride (3 kb overlap guaranteeing 100% coverage up to 1,000 aa; genes > 1,000 aa centered on a window seam truncate to one shortened row with worst-case `50% + 500 / L_aa`, whereas v0.21.0 `--fast tblastx` returned subjects whole; revcomp parity holds up to 12 kb; proteins align unclipped), and long shared homopolymers (e.g. 60-aa poly-Q) can shadow a single seed anchor.
- **Multi-Block Sharding (`--fast`):** Target-shuffle and 1-block vs. 4-block invariance are SHA-256 exact at matching block layouts.
- **Iterative `-e` / `-k` Invariance Scope (`-n` accepts `1` or `2`):** Since v0.25.1, `blastp` and `blastx` decouple internal candidate admission, Pass-1/Pass-2 profiles, and shared hit E-values from `-k` across all k (`-k k1` is the exact k1-target prefix of `-k k2`, 0 top-10 symdiff / 0.0 bitscore drift; swapped `tblastn`/`tblastx` paths are not yet `-k`-prefix-invariant), and `-e >= 1e-3` has 0 gained hits and 0 E-value changes between `-e 1e-3` and `-e 10`.
- **Encoder Training Overlap:** ProstT5-24L was pretrained on UniRef50 and AlphaFoldDB (identical to Foldseek-ProstT5).

---

## Citation

```bibtex
@software{tarashansky2026parallax,
  author  = {Tarashansky, Alexander},
  title   = {PARALLAX: Zero-Tuning Structural-Evolutionary Sequence Alignment},
  year    = {2026},
  version = {0.29.1},
  url     = {https://github.com/openevidence/parallax},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
