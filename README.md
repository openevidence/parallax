# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.13.0-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.13.0)
[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper_PDF-v0.2.0_preprint-b31b1b.svg)](https://github.com/openevidence/parallax/blob/main/paper/PARALLAX.pdf)

**PARALLAX** is a **zero-tuning-knob** structural–evolutionary sequence aligner for **`blastx`**, **`blastp`**, **`tblastn`**, and **`tblastx`**. It writes standard 12-column BLAST tabular (`outfmt 6`) output from one default, plus an explicit zero-neural **`--fast`** CPU mode and prebuilt database downloads (`parallax download-db`).

Default mode pairs a frozen **ProstT5-24L** encoder (MIT weights, 1.13 GiB) with memory-mapped indexing (5 B/res), GPU virtual-paged seeding, and Bayesian soft-3Di frameshift DP.

Passing `--fast` runs a pure C++ BLOSUM62 frameshift engine with zero GPU and zero `torch`, `transformers`, or `numba` import.

https://github.com/user-attachments/assets/7d64a236-d0f8-4a0d-b248-22f9737d34d3

*PARALLAX — Two atoms of iron (4:17 explainer; [full 1080p60 master MP4](https://github.com/openevidence/parallax/releases/download/v0.5.0/PARALLAX_explainer_1080p60.mp4)).*

```bash
pip install parallax-align
```

---

## What's New in v0.13.0

- **Zero-Torch Fast CPU Mode (`--fast`):** Explicit `--fast` flag across `makedb`, `blastx`, `blastp`, `tblastn`, and `tblastx` via portable C++ (`libparallax_seqcpu`, runtime CPUID AVX2 with bit-identical scalar fallback).
- **Instant Startup & Direct Reuse:** Starts in under 0.1 s without importing `torch`, `transformers`, or `numba`, and reuses `t_aa.npy` directly from any full ProstT5 `.pxdb` with zero rebuild.
- **Competitive CPU Frameshift Search:** On 4 unseen CDS tasks vs. 558k Swiss-Prot (32 threads, no GPU), `--fast` averages **16.76 s** / **0.5221** discovery (**0.8872** coverage), matching DIAMOND `--sensitive -F 15` wall time (16.86 s / 0.5285) and beating it on 5% frameshifts (12.73 s / 0.4660 vs. 18.55 s / 0.4620).
- **Higher Yield than Non-Frameshift CPU Defaults:** Beats DIAMOND `--sensitive` (0.4816) and MMseqs2 `-s 7.5` (0.4900 / 3,651 MB RAM) on 4-task mean discovery, and runs 4.0× faster than DIAMOND `--ultra -F 15` (66.63 s).
- **Prebuilt Reference Databases (`parallax download-db`):** One-command download of SHA-256-verified **UniProtKB/Swiss-Prot 2026_04** (576,073 proteins, CC BY 4.0) — full ProstT5 (761.1 MB) or `--fast` sequence-only (116.9 MB).
- **Zero-Dependency Safe Transfers:** Uses Python stdlib only with resumable HTTP Range downloads and strict pre-extraction archive checks; UniRef50 (~65 GB) is planned next on Hugging Face Hub ([hosting plan](docs/PREBUILT_INDEX_PLAN.md)).
- **Default ProstT5 Mode Unchanged:** Zero-byte output drift vs. v0.12.0 / v0.12.1 (SHA-256 identical on `cath40_blastp` and `dev_eve_pure`), direct `scoring_version = 11` `.pxdb` compatibility, and 0 regressions across all 204 default-mode metrics.

## Benchmarks at a Glance

![PARALLAX v0.13.0 Master Benchmarks](figures/fig_master_benchmarks_v0130.png)

Default PARALLAX v0.13.0 ran on 1× NVIDIA H100 80 GB GPU + 32 CPU threads (byte-identical to v0.12.0). `PARALLAX --fast`, **DIAMOND 2.2.9**, and **MMseqs2** ran head-to-head on one dedicated 32-core CPU host (fresh OS subprocess medians, zero GPU); **Foldseek-ProstT5** (`blastp` only) ran on 1× H100 GPU. All values come from the [benchmark results JSON](benchmarks/scorecard.json).

### Fast CPU Mode (`--fast`) Matched 32-Thread CPU Shootout (558k Swiss-Prot, Zero GPU)

| Method (32t CPU, same host) | Sulfolobus wall (s) | Sulfolobus disc | Synech. 300bp wall (s) | Synech. 300bp disc | Synech. 5% fs wall (s) | Synech. 5% fs disc | M. pneum. C4 wall (s) | M. pneum. C4 disc | Mean wall (s) | Mean RAM (MB) | Mean disc@1e-5 | Mean qcov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PARALLAX --fast (32t CPU)** | **33.01** | **0.5788** | **6.77** | **0.5010** | **12.73** | **0.4660** | **14.52** | **0.5428** | **16.76** | **1926.2** | **0.5221** | **0.8872** |
| DIAMOND 2.2.9 `--fast` | 3.04 | 0.4027 | 2.24 | 0.3260 | 2.50 | 0.1950 | 2.80 | 0.3854 | 2.65 | 890.3 | 0.3273 | 0.7915 |
| DIAMOND 2.2.9 `--sensitive` | 15.61 | 0.5783 | 12.34 | 0.5050 | 14.11 | 0.3070 | 14.55 | 0.5359 | 14.15 | 1007.5 | 0.4816 | 0.7797 |
| DIAMOND 2.2.9 `--sensitive -F 15` | 18.85 | 0.5939 | 13.19 | 0.5110 | 18.55 | 0.4620 | 16.85 | 0.5470 | 16.86 | 1011.5 | 0.5285 | 0.8769 |
| DIAMOND 2.2.9 `--ultra-sensitive` | 44.60 | 0.5874 | 29.06 | 0.5150 | 38.52 | 0.3080 | 38.67 | 0.5442 | 37.71 | 2716.5 | 0.4886 | 0.7803 |
| DIAMOND 2.2.9 `--ultra -F 15` | 84.43 | 0.6098 | 42.91 | 0.5200 | 68.84 | 0.4810 | 70.34 | 0.5608 | 66.63 | 2750.2 | 0.5429 | 0.8780 |
| MMseqs2 `-s 7.5` (`lcl\|` restored) | 19.30 | 0.5852 | 8.09 | 0.5160 | 19.51 | 0.3230 | 14.44 | 0.5359 | 15.34 | 3650.6 | 0.4900 | 0.7230 |

*8-thread check (`Synechocystis` 300 bp / `Sulfolobus` vs. 558k Swiss-Prot): `PARALLAX --fast` 17.29 s / 104.27 s, DIAMOND `--sensitive` 34.17 s / 39.18 s, DIAMOND `--sensitive -F 15` 34.57 s / 47.13 s, MMseqs2 `-s 7.5` 22.83 s / 55.74 s.*

*`PARALLAX --fast` 558k index build: 8.64 s, 719 MB RAM, 220.2 MB disk. Blind-2 Pure EVEs (no GPU): **0.800** recall at E ≤ 1e-5, **0.898** AUPRC, **0.00** FP/Mb in 4.5 s; 0 FPs at E ≤ 1e-5 across all 18 synthetic/reversed & 51–150 nt short-read nulls (hg38 intergenic 1k vs. 5k CATH40: 48/12/9 at 0.1/1e-3/1e-5).*

### Default Structural Mode: Independent Open Benchmark (9 Datasets + SCOPe40 2.08)

| Benchmark | Metric | Best Incumbent | PARALLAX v0.11.1 | **PARALLAX v0.13.0** | Delta vs. Best Incumbent |
|---|---|---:|---:|---:|---:|
| **SCOPe40 2.08 `blastp`** (1,000q → 22,422t) | SF AUC1 / Decoys 1e-3 / 1e-5 | Foldseek-ProstT5 GPU: 0.5833 / 64 / — | 0.5872 / 3 / 0 | **0.5905 / 3 / 0** | +0.0072 |
| **CATH40 `blastp`** (1,000q → 68,706t) | SF AUC1 / F1@1e-3 / Decoys | Foldseek-ProstT5 GPU: 0.5313 / 0.9221 / 86 | 0.5449 / 0.9128 / 9 | **0.5512 / 0.9145 / 9** | +0.0199 |
| **CATH40 `blastx` Full** (1,000q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.2254 / 0.8514 / 11 | 0.5134 / 0.9134 / 8 | **0.5192 / 0.9168 / 8** | +0.2938 |
| **CATH40 `blastx` 300 bp** (1,000q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.1802 / 0.8028 / 5 | 0.3617 / 0.8449 / 1 | **0.3660 / 0.8516 / 1** | +0.1858 |
| **CATH40 `blastx` 150 bp** (1,000q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.0905 / 0.5583 / 0 | 0.1392 / 0.5833 / 0 | **0.1397 / 0.5823 / 0** | +0.0492 |
| **CATH40 `blastx` ONT 5% fs** (500q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.0896 / 0.5841 / 1 | 0.1950 / 0.6999 / 0 | **0.1982 / 0.6999 / 0** | +0.1086 |
| **CATH40 5-Task Mean** | Mean SF AUC1 | Per-task best: 0.2234 *(DIAMOND `--ultra`: 0.1473)* | 0.3509 | **0.3549** | +0.1315 |
| ***Sulfolobus* CDS vs. 558k Swiss-Prot** (2,317q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.6098 / 0.8844 | 0.6724 / 0.8971 | **0.6754 / 0.8967** | +0.0656 |
| ***Synechocystis* 300 bp vs. 558k** (1,000q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.5200 / 0.9285 | 0.5460 / 0.9217 | **0.5450 / 0.9223** | +0.0250 |
| ***Synechocystis* 5% fs vs. 558k** (1,000q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.4810 / 0.8265 | 0.5440 / 0.8058 | **0.5460 / 0.8024** | +0.0650 |
| ***M. pneumoniae* Code 4 vs. 558k** (724q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.5608 / 0.8724 | 0.5967 / 0.8636 | **0.5967 / 0.8633** | +0.0359 |
| **Real Unseen CDS 4-Task Mean** | Mean Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.5429 / 0.8780 | 0.5898 / 0.8721 | **0.5908 / 0.8712** | +0.0479 |

### Default Structural Mode: Matched 3-Repeat 32-Thread CDS Speed, Host RAM & Solo-GPU VRAM (558k Swiss-Prot)

| Dataset | PARALLAX v0.10.2 | PARALLAX v0.11.1 | **PARALLAX v0.13.0 (Wall / RAM / VRAM)** | Delta vs. v0.11.1 |
|---|---:|---:|---:|---:|
| **Sulfolobus CDS** | 61.27 s / 15,524 MB / 29,633 MB | 64.75 s / 6,465 MB / 15,743 MB | **55.78 s / 6,179 MB / 11,907 MB** | -13.9% wall / -24.4% VRAM |
| **Synechocystis 300 bp** | 22.96 s / 14,241 MB / 10,119 MB | 20.89 s / 5,844 MB / 8,791 MB | **15.40 s / 5,560 MB / 6,361 MB** | -26.3% wall / -27.6% VRAM |
| **Synechocystis 5% fs** | 34.85 s / 14,460 MB / 23,057 MB | 38.24 s / 6,045 MB / 15,877 MB | **31.55 s / 5,760 MB / 10,335 MB** | -17.5% wall / -34.9% VRAM |
| **M. pneumoniae Code 4** | 35.05 s / 14,617 MB / 21,587 MB | 35.40 s / 6,007 MB / 20,055 MB | **27.41 s / 5,721 MB / 12,479 MB** | -22.6% wall / -37.8% VRAM |
| **4-Task Mean** | 38.53 s / 14,710 MB / 21,099 MB | 39.82 s / 6,090 MB / 15,117 MB | **32.54 s / 5,805 MB / 10,271 MB** | **-18.3% wall / -32.1% VRAM** |
| **CATH40 CLI (`blastp`, 1,000q)** | — | 16.62 s / 5,957 MB / 8,789 MB | **11.10 s / 5,691 MB / 4,781 MB** | **-33.2% wall / -45.6% VRAM** |

*Matched 3-repeat medians on one H100 host (`st_dev = 19`, steady-state encoder self-test cache; default ProstT5 kernels unchanged since v0.12.0).*

### Internal Dev & Held-Out Fold Panel (Default Structural Mode)

| Benchmark | Metric | Best Incumbent | PARALLAX v0.11.1 | **PARALLAX v0.13.0** |
|---|---|---:|---:|---:|
| **Dev SCOPe40 `blastx`** (2,000q → 23,352t) | Fam / SF / Fold / Decoys 1e-3 | DIAMOND `-F 15`: 0.420 / 0.205 / 0.0003 / 7 | 0.7951 / 0.5769 / 0.0645 / 13 | **0.7983 / 0.5804 / 0.0649 / 13** |
| **Blind-1 `blastx`** (1,000q → 6,658t, 251 folds) | Fam / SF / Fold / Decoys 1e-3 | DIAMOND `-F 15`: 0.432 / 0.220 / 0.0006 / 7 | 0.8406 / 0.6481 / 0.0912 / 0 | **0.8404 / 0.6532 / 0.0940 / 0** |
| **Blind-1 `blastp`** (1,000q → 6,658t, 251 folds) | Fam / SF / Fold / Decoys 1e-3 | Foldseek GPU: 0.856 / 0.672 / 0.091 / 30 | 0.8699 / 0.6873 / 0.1180 / 2 | **0.8706 / 0.6904 / 0.1195 / 2** |
| **Dev 150 bp / 300 bp** | Top-1 SF / F1@1e-3 (150 bp) | DIAMOND `-F 15`: 0.575 / 0.595 | 0.6853 / 0.6465 | **0.6893 / 0.6438** *(300 bp: 0.9043 / 0.8772)* |
| **Blind-1 150 bp** | Top-1 SF / F1@1e-3 / Prec | NCBI `blastx`: 0.620 / 0.652 / 0.998 | 0.7303 / 0.6846 / 1.0000 | **0.7251 / 0.6864 / 1.0000** |
| **Dev Long 0.5% / 2% / 5% indel** | Non-Self SF (per-domain) | DIAMOND `-F 15`: 0.725 / 0.593 / 0.352 | 0.8000 / 0.7017 / 0.4750 | **0.7983 / 0.7050 / 0.4783** |
| **Blind-1 Long 2.0% indel** | Non-Self SF / Cov / FP | DIAMOND `-F 15`: 0.602 / 0.993 / 0.000 | 0.6817 / 0.9967 / 0.0000 | **0.6950 / 0.9967 / 0.0000** |
| **Dev Pure Viral Fossils (EVEs)** | AUPRC / Rec@1e-5 / FP per Mb / Cov | DIAMOND `-F 15`: 0.9998 / 0.987 / 0.000 / 0.968 | 0.9765 / 0.8800 / 0.5614 / 0.9922 | **0.9979 / 1.0000** / 0.7018 / 0.9826 |
| **Blind-2 Chr III Pure EVEs** | AUPRC / Rec@1e-5 / FP per Mb / Cov | DIAMOND `-F 15`: 0.8800 / 0.840 / 0.000 / 0.818 | 0.8888 / 0.7600 / 0.0000 / 0.9844 | **0.9154 / 0.8400 / 0.0000** / 0.9767 |
| **Blind-3 *S. pombe*** (1,000 genes, excl. self) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.630 / 0.762 | 0.6350 / 0.7813 | **0.6380** / 0.7730 *(558k Swiss-Prot)* |
| **Blind-4 Viral Genomes** (500 genomes) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.806 / 0.835 | 0.8080 / 0.8487 | **0.8160** / 0.8376 *(558k Swiss-Prot)* |
| **10,000q Scale Throughput** (558k Swiss-Prot) | Queries / s | MMseqs2 `-s 7.5`: 232.9 | 98.2 *(101.8 s)* | **121.4** *(82.4 s)* |

### Null Calibration & Invariance Summary (v0.13.0)

| Null / Invariance Test | Default ProstT5 (v0.13.0) | **PARALLAX v0.13.0** |
|---|---:|---:|
| **Role-swap cath40 vs rev-sprot 2k blastp** (E ≤ 0.1 / 1e-3 / 1e-5) | 96 / 5 / 1 *(1.01×)* | **96 / 5 / 1** *(fast: 75 / 1 / 0)* |
| **Role-swap cath40 vs rev-sprot 2k blastx** (E ≤ 0.1 / 1e-3 / 1e-5) | 89 / 4 / 0 *(0.94×)* | **89 / 4 / 0** *(fast: 95 / 1 / 0)* |
| **Forward rev-sprot 2k vs cath34k blastp** (E ≤ 0.1 / 1e-3 / 1e-5) | 43 / 1 / 0 *(0.23×)* | **43 / 1 / 0** *(fast: 114 / 0 / 0)* |
| **Forward rev-sprot 2k vs cath34k blastx** (E ≤ 0.1 / 1e-3 / 1e-5) | 58 / 2 / 0 *(0.30×)* | **58 / 2 / 0** *(fast: 153 / 1 / 0)* |
| **Structureless dinuc 2k 5k / 558k / 558k x 2 blocks** (E ≤ 1e-3) | 0 / 0 / 0 *(18 / 8 / 3 @ 0.1)* | **0 / 0 / 0** *(fast all 4 scales: 0 @ 1e-3, 0 @ 1e-5)* |
| **Structureless lowcomp 1k 5k / 558k / 558k x 2 blocks** (E ≤ 0.1) | 0 / 0 / 0 | **0 / 0 / 0** *(fast: 0 / 0 / 0)* |
| **5,000q Adversarial Null vs. Dev 11,676t** (E ≤ 0.1 / 1e-3 / 1e-5) | 38 / 1 / 0 *(0.76%)* | **38 / 1 / 0** *(0.76%)* |
| **10 Matched Standard Nulls vs. Dev 11,676t** (E ≤ 0.1 min / max / 1e-5) | 10 / 32 / 0 *(0.11–0.34×)* | **10 / 32 / 0** *(0.11–0.34×)* |
| **Human Intergenic DNA vs. 5k CATH40** (E ≤ 1e-3 / 1e-5) | 30 / 16 | 30 / 16 |
| **Target-shuffle / Query-shuffle / RevComp / CPU-CUDA DP** (flips) | 0 / 0 / 0 / 0 | **0 / 0 / 0 / 0** *(fast: 0 / 0 / 0 / N/A)* |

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
parallax blastx -d targets.pxdb -q reads.fastq.gz -o hits.tsv.gz [--genetic-code 1] [--max-hsps 1]
parallax blastp -d targets.pxdb -q query_proteins.faa -o hits_blastp.tsv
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

1. **Structural–Evolutionary Mode (`esm3di.py`, `dp.py`, `prefilter.py`, `evalue.py`):** Frozen ProstT5-24L (group-32 `int8`, bitwise-verified bfloat16 T5 + `rms1024`) emits soft-3Di profiles, 3-bit confidence, and 2 B/res RVQ PSSMs into block-sharded mmap `.pxdb` stores (5 B/res + 64 B/target PQ-64), paired with IEEE-754 float32 frameshift DP and 3-layer MGF + reverse-target E-values.
2. **Fast CPU Mode (`fast_cpu.py`, `csrc/parallax_seqcpu.cpp`):** Runs a 1-pass R11 weight-7 spaced-seed prefilter (4 shapes, 4 MB Bloom filter, inline 6-AA BLOSUM62 filter), banded ±48-AA frameshift Gotoh DP, runtime CPUID AVX2 striped SW (bit-identical scalar fallback), two-sided BLOSUM62 Layer-2 MGF, and Layer-3 reverse-target E-values (`alp_fast_b62.json`).
3. **Prebuilt Databases (`_download_db.py`):** Stdlib-only downloader supporting GitHub Releases and future multi-part Hugging Face Hub archives, enforcing streaming SHA-256 verification, HTTP Range resume, strict pre-extraction path-traversal / symlink / hardlink rejection, and atomic directory promotion.

<details>
<summary>Fixed Algorithmic Constants Audit (Open Empirical Constants)</summary>

- **Default ProstT5 mode (4 open empirical constants):** `same_gene_span` (15,000 nt), AA Bartlett hinge (2.05 nats), repeat scale/lag (14.0 / 8), and 3Di comp-bias (−0.60 / 0.95 / 20). `c_cal = 0.6901` and `w_3di_max = 0.7212` are calibration-derived (`dev_sprot50k.faa`, `n_targets_sample = 2,000`).
- **Fast CPU mode (`--fast`):** `alp_fast_b62.json` is calibration-derived via conditional Gumbel MLE (`h_entropy` 0.38, `K_rev` half of `K0` for 2-strand `blastx`).
- **Fixed `--fast` constants:** BLOSUM62 (11, 1, F=15, stop -4), 4 spaced seeds (smooth dial), min ungapped 28 (flat below), X-drop 16 (flat), base shortlist 128 (extended via Karlin–Altschul ungapped E-values to `-k`), half-band 48, DNA overlapping window 12,000 nt / stride 9,000 nt (proteins un-windowed), seed floors 16 / 14 / 10, and Layer-2 pre-screen 1.25×.

</details>

---

## Known Limitations & Honest Tradeoffs

- **Fast CPU vs. Full Structural Mode:** `--fast` is sequence-only (BLOSUM62). Excluding frameshifts, 3-task CDS discovery is 0.5409 vs. 0.5397 (DIAMOND `--sensitive`), 0.5457 (MMseqs2), and 0.5506 (DIAMOND `--sensitive -F 15`); for twilight-zone structural homology (CATH40 0.145 vs. 0.551), use default ProstT5 mode.
- **Fast CPU Platform & Option Scope:** On Linux, `--fast` uses OpenMP multi-threading; on macOS, `--fast` runs single-threaded. `--max-hsps` and `--resume` apply to default mode only, and `tblastn`/`tblastx --fast` emit one best HSP per pair.
- **Large `tblastn --fast` Queries:** Querying thousands of proteins against one long contig can drop a protein's only hit beyond the 128-target per-window shortlist (293 of 303 retained in a 20,000-protein query).
- **Fast CPU Contigs, Memory & Repeats:** Query streaming bounds RAM across records (not within one giant chromosome), `-k` caps hits per query record, DNA queries > 12 kb window at 12 kb / 9 kb stride (splitting genes > 1,000 aa across window edges; revcomp parity holds up to 12 kb; proteins align unclipped), and long shared homopolymers (e.g. 60-aa poly-Q) can shadow a single seed anchor.
- **Multi-Block Sharding (`--fast`):** Target-shuffle invariance is SHA-256 exact for both 1-block and multi-block indexes at matching block layouts; changing block count can vary secondary candidate ranks because base shortlists form per block.
- **Encoder Training Overlap & Default-Mode Notes:** ProstT5-24L was pretrained on UniRef50 and AlphaFoldDB (identical to Foldseek-ProstT5). Default ProstT5 mode is byte-identical to v0.12.0/v0.12.1 (see [CHANGELOG.md](CHANGELOG.md) for the full v0.12.0 tradeoff history).

---

## Citation

```bibtex
@software{tarashansky2026parallax,
  author  = {Tarashansky, Alexander},
  title   = {PARALLAX: Zero-Tuning Structural-Evolutionary Sequence Alignment},
  year    = {2026},
  version = {0.13.0},
  url     = {https://github.com/openevidence/parallax},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
