# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.16.1-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.16.1)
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

## What's New in v0.16.1 (macOS Wheel Packaging Fix over v0.16.0)

- **macOS `arm64` Wheel Test Portability Fix:** Replaced Linux-only `/proc/self/status` peak-RSS reading in `test_e013_traceback_vmhwm_sublinear_regression` with a cross-platform Linux `/proc` + macOS `resource.getrusage(RUSAGE_SELF).ru_maxrss` helper so macOS `arm64` wheel builds pass every test cleanly. Zero library algorithm or output changes vs. v0.16.0 (100% SHA-256 bit-exact across all modes).

### Highlights from v0.16.0

- **Universal PQ-64 Fold-Manifold Whitening & 3-Channel Harmonic Corroboration:** Adds a zero-retraining Fisher-Rao midpoint whitener (`univ_pq_fr_v12.npz`) and a third corroborated E-value channel (`min(E_evo, E_J_local, E_J_corrob)`, Bonferroni M=3 in `libparallax_arrays` ABI v2) with zero `.pxdb` format changes. Remote superfamily AUC1 jumps to 0.5908 on CATH40 `blastp` (+3.95 pp), 0.5531 on CATH40 `blastx` (+3.39 pp), 0.3930 on 300 bp (+2.69 pp), and 0.6244 on SCOPe40 2.08 (+3.39 pp vs. v0.15.1 0.5905, +4.11 pp over Foldseek-ProstT5).
- **Held-Out Fold & Viral-Fossil Gains With Tight Null Control:** Held-out Blind-1 jumps to 0.7172 (`blastp`, +2.68 pp) and 0.6655 (`blastx`, +1.23 pp); Dev EVE trims false positives from 5 to 4 (0.7018 to 0.5614 FP/Mb) at 74/75 recall (vs. 75/75), and Blind-2 EVE holds 21/25 recall (0.9115 AUPRC / 0.00 FP/Mb). Every null stays at or below v0.15.1 at E ≤ 0.1 (`RS_bp` 95, `RS_bx` 86, long queries ≥1,000 AA 39 vs. 42, tiny 100-target DB 50 vs. 76, 5,000q adversarial 25 vs. 38, all 10 standard nulls 0 at E ≤ 1e-5).
- **Exact Multi-Block & Small-Database Invariance:** Bundles a universal PQ-64 codebook (`pq_centroids_univ`) inside `univ_pq_fr_v12.npz` so `makedb` skips per-database k-means and produces bit-identical results across 1-block vs. 4-block indexes and cross-block target shuffles (0 flips across 6,534 hits), while staying backward-compatible with prebuilt v0.13.0 Swiss-Prot `.pxdb` indexes.
- **2-Level Sub-Linear Checkpoint Traceback & Exact Gotoh Gene-Span Bound:** Replaces the O(L_q × L_t) traceback matrix with a 2-level Griewank checkpoint pass (1-pass fast path for ≤2,048 query rows, 16 MiB shrink-back, 22× less memory on Titin-scale alignments, bit-exact across 168k+ pairs) and retires the hardcoded 15 kb `same_gene_span` constant via the exact RVQ-aware Gotoh positivity bound (single-alignment coverage on synthetic 7,096-AA and 18,000-AA coding sequences jumps from 27–33% to 100%).
- **`--fast` CPU Mode (PR #27) & Bounded Structural Chunking:** Keeps `blastx`/`blastp --fast` (ABI v6) 100% SHA-256 bit-exact to v0.15.1 (5.66 s mean / 510.9 MB RAM at 32t) while incorporating PR #27's unrounded E-value rescaling and ranking in `tblastn`/`tblastx --fast`; 3 Mbp structural query chunking in both CLI (`parallax blastx`) and Python API keeps Dev EVE peak host RAM at 6.97 GB (vs. 6.99 GB in v0.15.1).

## Benchmarks at a Glance

![PARALLAX v0.16.0 Master Benchmarks](figures/fig_master_benchmarks_v0160.png)

Default PARALLAX v0.16.0 ran on 1× NVIDIA H100 GPU + 16–32 CPU threads (paired in the same container against v0.15.1). `PARALLAX --fast`, **DIAMOND 2.2.9**, and **MMseqs2** ran head-to-head on one 32-core x86-64 AVX2 CPU host (10× interleaved medians for PARALLAX, 3× for incumbents, zero GPU); **Foldseek-ProstT5** ran on 1× H100. All values come from [scorecard.json](benchmarks/scorecard.json).

### Fast CPU Mode (`--fast`) Matched 32-Thread CPU Shootout (558k Swiss-Prot, `-e 1e-3 -k 500`, `MALLOC_ARENA_MAX=4`, Zero GPU)

| Method (32t CPU, same host) | Sulfolobus wall (s) | Sulfolobus disc | Synech. 300bp wall (s) | Synech. 300bp disc | Synech. 5% fs wall (s) | Synech. 5% fs disc | M. pneum. C4 wall (s) | M. pneum. C4 disc | Mean wall (s) | Mean RAM (MB) | Mean disc@1e-5 | Mean qcov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PARALLAX --fast (32t CPU)** | **10.79** | **0.5844** | **2.56** | **0.5080** | **4.49** | **0.4740** | **4.80** | **0.5428** | **5.66** | **510.9** | **0.5273** | **0.8847** |
| PARALLAX v0.15.0 --fast | 13.74 | 0.5844 | 3.06 | 0.5080 | 5.49 | 0.4740 | 5.88 | 0.5428 | 7.04 | 588.1 | 0.5273 | 0.8847 |
| DIAMOND 2.2.9 `--fast` | 2.44 | 0.4027 | 1.91 | 0.3260 | 2.17 | 0.1950 | 2.48 | 0.3854 | 2.25 | 760.5 | 0.3273 | 0.7915 |
| DIAMOND 2.2.9 `--sensitive` | 13.74 | 0.5783 | 11.01 | 0.5050 | 11.22 | 0.3070 | 11.88 | 0.5359 | 11.96 | 817.5 | 0.4815 | 0.7797 |
| MMseqs2 `-s 7.5` (`lcl\|` restored) | 15.61 | 0.5844 | 6.90 | 0.5170 | 15.93 | 0.3230 | 11.11 | 0.5359 | 12.39 | 2922.4 | 0.4901 | 0.7233 |
| DIAMOND 2.2.9 `--sensitive -F 15` | 16.07 | 0.5939 | 11.10 | 0.5110 | 14.24 | 0.4620 | 14.35 | 0.5470 | 13.94 | 822.6 | 0.5285 | 0.8769 |
| DIAMOND 2.2.9 `--ultra-sensitive` | 44.48 | 0.5874 | 26.10 | 0.5150 | 34.18 | 0.3080 | 35.88 | 0.5442 | 35.16 | 2205.9 | 0.4887 | 0.7803 |
| DIAMOND 2.2.9 `--ultra -F 15` | 95.47 | 0.6098 | 39.65 | 0.5200 | 66.08 | 0.4810 | 64.16 | 0.5608 | 66.34 | 2232.0 | 0.5429 | 0.8780 |

*8-thread check (`Synechocystis` 300 bp / `Sulfolobus` vs. 558k Swiss-Prot, 3× matched medians on the same host): `PARALLAX --fast` 6.11 s / 32.41 s (435 / 624 MB), v0.15.0 7.58 s / 43.06 s (477 / 751 MB), DIAMOND 2.2.9 `--sensitive` 30.72 s / 34.69 s (759 / 768 MB).*

*`PARALLAX --fast` 558k index build (5× matched medians): 4.93 s (v0.15.0: 7.53 s), 487.2 MB RAM (v0.15.0: 731.3 MB), 220.2 MB disk.*

*Viral fossils & nulls (bit-exact to v0.15.0, no GPU): Blind-2 **0.9311** AUPRC / **0.760** recall@1e-5 / **0.00** FP/Mb; Dev **0.9550** AUPRC / **0.947** recall / **0.00** FP/Mb; 0 FPs at E ≤ 1e-5 on reversed-Swiss-Prot, 4-scale dinuc-shuffled, low-complexity, `tblastn`/`tblastx`, and 51–150 nt short-read nulls (CATH40 DNA decoys: 3/1, 2/0, 1/0; hg38 intergenic: 58/12/9).*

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
| **10,000q Scale Throughput** (558k Swiss-Prot) | Queries / s | MMseqs2 `-s 7.5`: 232.9 | 121.4 *(82.4 s)* | **98.8** *(101.2 s)* |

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
| **Target-shuffle / Query-shuffle / RevComp / CPU-CUDA DP** (flips) | 0 / 0 / 0 / 0 | **0 / 0 / 0 / 0** *(plus 1b == 4b == 4b shuf: 0 / 6,534 flips!)* |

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
2. **Fast CPU Mode (`fast_cpu.py`, `csrc/parallax_seqcpu.cpp`):** Runs a 6-shape R11 weight-7 spaced-seed prefilter with compact-address inline packing, near-lossless collision-free same-diagonal deduplication, 1-shape-at-a-time seed-table reuse, and adaptive L2-resident Bloom filtering, banded ±48-AA frameshift Gotoh DP, runtime CPUID AVX2 striped SW (bit-identical scalar fallback), two-sided BLOSUM62 Layer-2 MGF, and Layer-3 reverse-target E-values (`alp_fast_b62.json`).
3. **Prebuilt Databases (`_download_db.py`):** Stdlib-only downloader supporting GitHub Releases and future multi-part Hugging Face Hub archives, enforcing streaming SHA-256 verification, HTTP Range resume, strict pre-extraction path-traversal / symlink / hardlink rejection, and atomic directory promotion.

<details>
<summary>Fixed Algorithmic Constants Audit (Open Empirical Constants)</summary>

- **Default ProstT5 mode (3 open empirical constants; `same_gene_span` retired in v0.16.0):** AA Bartlett hinge (2.05 nats), repeat scale/lag (14.0 / 8), and 3Di comp-bias (−0.60 / 0.95 / 20). `same_gene_span` (15,000 nt) was replaced in v0.16.0 by the exact RVQ-aware Gotoh positivity bound (`gotoh_nt_per_target_aa`), and `univ_pq_fr_v12.npz` is calibration-derived (`dev_sprot50k`, zero-leakage filtered). Retrieval caps (live `blastx` dense cap `SPARSE_TOP_K = 128` [64/128/256 -> 0.5453/0.5531/0.5611, 0 decoy/null shift], `blastp` dense cap 256 [inactive at default `-k 500`], and sub-window budget `2 × SPARSE_TOP_K` with floor 8) are verified smooth across 0.5×–2× C3 sweeps (dead `DENSE_TOP_K = 48` removed). `c_cal = 0.6901` and `w_3di_max = 0.7212` are calibration-derived (`dev_sprot50k.faa`, `n_targets_sample = 2,000`).
- **Fast CPU mode (`--fast`, 4 open sensitive prefilter knobs):** `FAST_N_SHAPES = 6`, `FAST_MIN_UNGAP = 28`, `S7_SINGLE = 26`, and `S7_WEAK = 18` (`FAST_DIAG_WIN = 48` is flat across 24–96); `alp_fast_b62.json` is calibration-derived via conditional Gumbel MLE (`h_entropy` 0.38, `K_rev` half of `K0` for 2-strand `blastx`).
- **Fixed `--fast` constants:** BLOSUM62 (11, 1, F=15, stop -4), 6 spaced seeds (`FAST_N_SHAPES = 6`), two-hit diagonal window 48 AA (`FAST_DIAG_WIN = 48`, flat 24–96), seed score floors 18 / 26 (`S7_WEAK` / `S7_SINGLE`), min ungapped 28 (flat below), X-drop 16 (flat), base shortlist 128 (extended via Karlin–Altschul ungapped E-values to `-k`), half-band 48, DNA overlapping window 12,000 nt / stride 9,000 nt (proteins un-windowed), and Layer-2 pre-screen 1.25×.

</details>

---

## Known Limitations & Honest Tradeoffs

- **Fast CPU vs. Full Structural Mode:** `--fast` is sequence-only (BLOSUM62). Excluding frameshifts, 3-task CDS discovery is 0.5451 vs. 0.5397 (DIAMOND `--sensitive`), 0.5457 (MMseqs2), and 0.5506 (DIAMOND `--sensitive -F 15`); for twilight-zone structural homology (CATH40 0.154 vs. 0.591), use default ProstT5 mode.
- **Fast CPU Platform & Option Scope:** On Linux, `--fast` uses OpenMP multi-threading; on macOS, `--fast` runs single-threaded. `--max-hsps` and `--resume` apply to default mode only, and `tblastn`/`tblastx --fast` emit one best HSP per pair.
- **Large `tblastn --fast` Queries:** Querying thousands of proteins against one long contig can drop a protein's only hit beyond the 128-target per-window shortlist (measured in v0.14.0 as 292 of 303 retained in a 20,000-protein query).
- **Fast CPU Contigs, Memory & Repeats:** Query streaming bounds RAM across records (not within one giant chromosome), `-k` caps hits per query record, DNA queries > 12 kb window at 12 kb / 9 kb stride (splitting genes > 1,000 aa across window edges; revcomp parity holds up to 12 kb; proteins align unclipped), and long shared homopolymers (e.g. 60-aa poly-Q) can shadow a single seed anchor.
- **Multi-Block Sharding (`--fast`):** Target-shuffle invariance is SHA-256 exact for both 1-block and multi-block indexes at matching block layouts; changing block count can vary secondary candidate ranks because base shortlists form per block.
- **Encoder Training Overlap & Default-Mode Notes:** ProstT5-24L was pretrained on UniRef50 and AlphaFoldDB (identical to Foldseek-ProstT5). Default ProstT5 mode adds PQ-64 Fold-Manifold 3-channel corroboration and 2-level Griewank checkpoint traceback in v0.16.0; `blastx`/`blastp --fast` stays 100% SHA-256 bit-exact to v0.15.1 while `tblastn`/`tblastx --fast` includes PR #27's unrounded E-value ranking (see [CHANGELOG.md](CHANGELOG.md)).

---

## Citation

```bibtex
@software{tarashansky2026parallax,
  author  = {Tarashansky, Alexander},
  title   = {PARALLAX: Zero-Tuning Structural-Evolutionary Sequence Alignment},
  year    = {2026},
  version = {0.16.1},
  url     = {https://github.com/openevidence/parallax},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
