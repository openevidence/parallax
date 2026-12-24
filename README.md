# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.19.0-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.19.0)
[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper_PDF-v0.2.0_preprint-b31b1b.svg)](https://github.com/openevidence/parallax/blob/main/paper/PARALLAX.pdf)

**PARALLAX** is a **zero-tuning-knob** structural–evolutionary sequence aligner for **`blastx`**, **`blastp`**, **`tblastn`**, and **`tblastx`**. It writes standard 12-column BLAST tabular (`outfmt 6`) output from one default, plus an explicit zero-neural **`--fast`** CPU mode and prebuilt database downloads (`parallax download-db`).

Default mode pairs a frozen **ProstT5-24L** encoder (MIT weights, 1.13 GiB) with memory-mapped indexing (5 B/res), GPU virtual-paged seeding, and Bayesian soft-3Di frameshift DP.

Passing `--fast` runs a pure C++ BLOSUM62 projective ancestral-evidence frameshift engine with zero GPU and zero `torch`, `transformers`, or `numba` import.

https://github.com/user-attachments/assets/7d64a236-d0f8-4a0d-b248-22f9737d34d3

*PARALLAX — Two atoms of iron (4:17 explainer; [full 1080p60 master MP4](https://github.com/openevidence/parallax/releases/download/v0.5.0/PARALLAX_explainer_1080p60.mp4)).*

```bash
pip install parallax-align
```

---

## What's New in v0.19.0

- **Projective Ancestral-Evidence `--fast` Pure-CPU Engine (`libparallax_seqcpu` ABI v8):** Replaces `--fast` standalone pairwise rescoring with a zero-neural projective ancestral-evidence model using 7 projective lines (`FAST_N_SHAPES = 7`, 4 exact residues + 12-residue context check, `FAST_FS = FAST_GO = 11`, no two-hit diagonal window) that reconstructs per-query evolutionary evidence from a fixed top-128 candidate panel (independent of `-k`), scores excess evidence with a conservative two-sided likelihood ratio (`min(lr1, lr2)`), and retires 8 legacy `--fast` empirical constants.
- **`--fast` Pure-CPU Leads on 4-CDS Discovery and All 6 Structural Superfamily AUC1s (Zero GPU):** Across 5× warm alternating 32-thread runs vs. v0.18.0, 4-species CDS discovery jumps from 0.5273 to **0.5534** (+2.61 pp, ahead of DIAMOND 2.2.9 `--ultra -F 15` at 0.5429 and MMseqs2 at 0.4901; separate same-host comparison showed 6.98× lower 4-CDS wall time than DIAMOND `--ultra -F 15`). All 6 structural superfamily AUC1 panels surpass both DIAMOND `--ultra` and MMseqs2 with 0 strict decoys@1e-5: SCOPe40 0.1330 → **0.2157** (+8.27 pp), CATH40 `blastp` 0.1536 → **0.2263**, CATH40 `blastx` 0.1522 → **0.2294**, 300 bp 0.1115 → **0.1868**, 150 bp 0.0588 → **0.0952**, and 5% fs 0.0551 → **0.1070**. On fixed-threshold `F1@1e-3`, `--fast` leads on 5% frameshift (**0.6675** vs. 0.5841 DIAMOND / 0.2948 MMseqs2), beats MMseqs2 on SCOPe40 (0.8335 vs. 0.8317), CATH40 `blastx` (0.8318 vs. 0.8275), and 300 bp (0.7735 vs. 0.7716), and trails DIAMOND `--ultra` on the five non-frameshift suites (SCOPe40 0.8335 vs. 0.8448, CATH40 `blastp` 0.8202 vs. 0.8438, `blastx` 0.8318 vs. 0.8514, 300 bp 0.7735 vs. 0.8028, 150 bp 0.5044 vs. 0.5583).
- **Matched-DB 33,333-Read Advantage, 3.2× Lower Host RAM & Tandem-Repeat Suppression:** On 33,333 simulated 150-nt reads searched against the exact same 558,661 Swiss-Prot proteins (3× warm alternating 32-thread medians), `PARALLAX v0.19.0 --fast` recovers **13,077** reads@1e-5 in **64.69 s** at **875.3 MB** RAM — beating `DIAMOND 2.1.3 --ultra-sensitive -F 15` (12,589 reads, 52.64 s, 2521.2 MB) by **+488 reads** at 2.88× less RAM, `DIAMOND 2.1.3 --sensitive` (12,064 reads, 17.16 s, 1003.9 MB) by **+1,013 reads**, and `PARALLAX v0.18.0 --fast` (11,906 reads, 35.42 s, 2839.5 MB) by **+1,171 reads** at 3.24× less RAM. Tandem-repeat false hits vs. 558k drop from 307/198/132 to **4/1/0** (full) and 153/23/9 to **16/1/0** (150 bp), with exact `-k` invariance (0 shifts across `-k 25` vs. `-k 500`), `16t == 32t` SHA-256 parity, log-space stop-free `prior` stability up to 50 kb ORFs, and flat `tblastn` sensitivity from 10 kb to 15 Mb contigs.
- **Matrix-Only Karlin–Altschul Stationary `pi_0` Local 3Di Compositional Bias (`libparallax_arrays` ABI v5):** Replaces the hardcoded 3Di composition-bias floor (−0.60 / 0.95 / 20) in default GPU/CPU mode with the exact stationary equilibrium mean `mu_0 = -0.613987`, `alpha_0 = 1.0`, and half-width `round(2 * exp(H(pi_0))) = 23` (twice the effective number of 3Di states, where 2 is a chosen multiplier) directly from `MAT3DI_NATS`. Pre-v0.19 `.pxdb` indexes stay 100% SHA-256 bit-exact by recomputing `t_bias` in memory on open (~0.3 s at 32 threads / 2.3 s at 4 threads; re-running `makedb` avoids the open-time recomputation).
- **9 of 10 Default GPU Benchmarks Improve and 1 Ties, With Fewer Full-Length Decoys:** On paired 3× warm H100 medians vs. v0.18.0, 9 of 10 structural and CDS benchmarks improve and 1 ties (*Synechocystis* 5% fs 541 == 541), with fewer decoys on full-length suites (SCOPe40 3 → 1, CATH40 `blastp` 11 → 10, CATH40 `blastx` 10/2 → 8/1) and unchanged decoys on short-read/frameshift suites: SCOPe40 0.6342 → **0.6379** (+0.37 pp), CATH40 `blastp` 0.5983 → **0.6036** (+0.53 pp, wrong-fold 960 → 946), CATH40 `blastx` 0.5712 → **0.5732** (wrong-fold 841 → 794), 300 bp strict non-self 0.4258 → **0.4294** (default 0.4404), 150 bp strict non-self 0.1647 → **0.1668** (default 0.1873), 5% fs strict non-self 0.2252 → **0.2345** (+0.93 pp; default 0.2693, +1.19 pp), and +7 more real CDS hits@1e-5 (*Sulfolobus* 1,565 → 1,569, *Synechocystis* 300 bp 546 → 548, *M. pneumoniae* 432 → 433 of 724).
- **Honest Tradeoffs:** In `--fast` mode, ancestral evidence reconstruction raises 4-CDS mean wall time from 5.26 s to 9.15 s, 33,333-read wall time from 35.42 s to 64.69 s (vs. 52.64 s for DIAMOND `--ultra -F 15` and 17.16 s for `--sensitive` on the same 558,661 proteins), and `--fast` CATH40 wrong-fold queries@1e-3 (`blastp` 52 → 69, `blastx` 55 → 77, 300 bp 34 → 50, 5% fs 8 → 16) alongside the +3.6–+8.3 pp AUC1 gains. On small databases, loose `--fast` E-values at E ≤ 0.1 run 1.3×–1.6× nominal (2k reversed proteins: 95 → 127 `blastp` and 108 → 134 `blastx` vs. 95 expected; reversed DNA vs. 5k proteins: 225 → 307 vs. 190 expected; ≤ 2 at E ≤ 1e-3 and 0 at E ≤ 1e-5), and `--fast` E-values are database-relative (calibrated conditional on the top-128 panel). In default GPU mode, Dev EVE false positives tick from 4 to 5 (0.5333 → 0.6667 FP/Mb at equal 0.1867 recall, AUPRC 0.2580 → 0.2578), SCOPe40/CATH40 `blastp` F1@1e-3 shifts by −0.16/−0.11 pp, and *Synechocystis* 5% fs / *M. pneumoniae* warm H100 wall times rise by ~1.0–1.2 s.

### Highlights from v0.18.0

- **Zero-Knob Aligned-Footprint 3Di Profile Refinement (`-n 2` default, `-n 1` single-pass):** Default `blastp` and `blastx` refine query 3Di profiles over aligned Pass-1 homolog footprints using Henikoff (1994) AA sequence weights, MGF-calibrated Bayesian log-odds mixing (`beta = LAM_3DI_JOINT = 0.4127`), posterior-mode state selection, per-locus isolation, and full 2-round Bonferroni charging (`min(2*E1, max(2*E2, g_floor))`).
- **2.4×–3.9× Faster DNA Encoding & Lower VRAM on All 13 GPU Workloads:** Whole-frame shadow-ORF pruning, long-target SM-occupancy fix, zero-copy aliased fused-QKV weights, and a 1.5 GiB CUDA traceback scratch cap cut peak allocated VRAM by 0.55–6.13 GB across every workload (≤ 12.58 GB even on 80 GB H100).
- **Bit-Exact GPU Box-Column Traceback & Full-Size Invariance (`NATIVE_ABI_VERSION = 16`):** Warp-parallel CUDA box-column traceback matches CPU IEEE-754 Gotoh bit-for-bit; full-size 68,706-target CATH40 and 30,178-target SCOPe40 runs (including 7,541-query 4.96 Mnt streamed `blastx`) show 0 gained / 0 lost at E ≤ 1e-3 across 1-block vs. 4-block and 0 gained / 0 lost / 0 E-value changes at E ≤ 1e-3 under full target-row permutation.

### Highlights from v0.17.0 & v0.16.0

- **1.87× Faster Large-Scale GPU Search & Fejer–Bartlett `tau_LR` (v0.17.0):** Transposed-wavefront FP32 CUDA Gotoh, fused-QKV attention, L2-tiled prefiltering, Andrews AR(1) plug-in Fejer–Bartlett long-run variance (`tau_LR`), and global multi-block merging cut 10k × 558k wall time 1.87× and tandem-repeat FPs from 265 to 1.
- **Universal PQ-64 Fold-Manifold Whitening & 2-Level Checkpoint Traceback (v0.16.0):** Fisher–Rao midpoint whitener (`univ_pq_fr_v12.npz`), 3-channel harmonic corroboration, Griewank sub-linear checkpoint traceback (22× less memory on Titin-scale alignments), and RVQ-aware Gotoh gene-span bound.

## Benchmarks at a Glance

![PARALLAX v0.16.0 Master Benchmarks](figures/fig_master_benchmarks_v0160.png)

Default PARALLAX v0.19.0 vs. v0.18.0 ran on 1× NVIDIA H100 80GB (3× warm alternating medians); `PARALLAX --fast` v0.19.0 vs. v0.18.0 ran on one 32-core x86-64 CPU host (5× warm alternating medians, zero GPU). All paired v0.19.0 receipts are recorded in [benchmarks/v0190_paired_summary.json](benchmarks/v0190_paired_summary.json) (prior v0.16.0 cross-incumbent tables below are retained for historical comparison).

### Default Structural Mode: Same-Container Warm Alternating H100 Comparison (v0.18.0 vs. v0.19.0)

*3× alternating interleaved warm-cache medians (`old, new, new, old, old, new`) on 1× NVIDIA H100 80GB after explicit OS page-cache warmup ([benchmarks/v0190_paired_summary.json](benchmarks/v0190_paired_summary.json)). Short-read and frameshift CATH40 rows report strict non-self (`exclude_self_seeds=True`) SF AUC1 and F1@1e-3 first, with default source-protein-in-DB values in parentheses.*

| Benchmark (1× NVIDIA H100 80GB, warm 3× median) | v0.18.0 Wall / VRAM | **v0.19.0 Wall / VRAM** | VRAM Delta | v0.18.0 SF / F1@1e-3 (or Hits@1e-5) | **v0.19.0 SF / F1@1e-3 (or Hits@1e-5)** |
|---|---:|---:|---:|---:|---:|
| **10,000q `blastp` vs. 558k Swiss-Prot** | 61.94 s / 12.54 GB | **62.79 s / 12.58 GB** | +0.04 GB | 161.4 q/s | **159.3 q/s** |
| **SCOPe40 2.08 `blastp`** (1,000q → 22,422t) | 2.83 s / 7.21 GB | **2.89 s / 7.21 GB** | +0.00 GB | 0.6342 / 0.9264 | **0.6379 / 0.9248** |
| **CATH40 `blastp`** (1,000q → 68,706t) | 2.74 s / 7.07 GB | **2.81 s / 7.07 GB** | +0.00 GB | 0.5983 / 0.9257 | **0.6036 / 0.9246** |
| **CATH40 `blastx` Full** (1,000q) | 8.40 s / 7.00 GB | **8.55 s / 7.00 GB** | +0.00 GB | 0.5712 / 0.9241 | **0.5732 / 0.9253** |
| **CATH40 `blastx` 300 bp** (1,000q) | 5.74 s / 5.05 GB | **5.88 s / 5.06 GB** | +0.01 GB | 0.4258 / 0.8602 *(0.4372 / 0.8608)* | **0.4294 / 0.8603** *(0.4404 / 0.8633)* |
| **CATH40 `blastx` 150 bp** (1,000q) | 3.04 s / 5.03 GB | **3.11 s / 5.05 GB** | +0.02 GB | 0.1647 / 0.5931 *(0.1848 / 0.5818)* | **0.1668 / 0.5931** *(0.1873 / 0.5818)* |
| **CATH40 `blastx` ONT 5% fs** (500q) | 4.50 s / 7.24 GB | **4.56 s / 7.24 GB** | +0.00 GB | 0.2252 / 0.6965 *(0.2574 / 0.6997)* | **0.2345 / 0.6940** *(0.2693 / 0.7047)* |
| ***Sulfolobus* CDS vs. 558k** (2,317q) | 66.96 s / 11.43 GB | **67.69 s / 11.44 GB** | +0.01 GB | 1,565 (0.6754) | **1,569 (0.6772)** |
| ***Synechocystis* 300 bp vs. 558k** (1,000q) | 10.77 s / 10.45 GB | **11.51 s / 10.46 GB** | +0.01 GB | 546 (0.5460) | **548 (0.5480)** |
| ***Synechocystis* 5% fs vs. 558k** (1,000q) | 32.99 s / 10.49 GB | **34.20 s / 10.52 GB** | +0.03 GB | 541 (0.5410) | **541 (0.5410)** |
| ***M. pneumoniae* Code 4 vs. 558k** (724q) | 25.34 s / 10.83 GB | **26.31 s / 10.85 GB** | +0.02 GB | 432 (0.5967) | **433 (0.5981)** |
| **Dev EVE Contigs** (1,500q → 4,542t) | 115.52 s / 7.48 GB | **116.21 s / 7.48 GB** | +0.00 GB | 0.2580 / 0.1867 / 4 FP | **0.2578 / 0.1867 / 5 FP** |
| **5,000-Protein `makedb`** | 7.53 s / 7.07 GB | **7.54 s / 7.07 GB** | +0.00 GB | 663.8 seq/s | **663.1 seq/s** |
| **Peak Host RAM (`VmHWM`)** | 11,038.0 MB | **11,058.6 MB** | +0.2% | — | **+20.6 MB** |

### Fast CPU Mode (`--fast`) 32-Thread CPU Comparison (558k Swiss-Prot, `-e 1e-3 -k 500`, `MALLOC_ARENA_MAX=4`, Zero GPU)

*Paired `PARALLAX v0.19.0 --fast` and `v0.18.0 --fast` rows are 5× warm alternating medians on the same 32-core host (reporting Peak RAM `VmHWM`); historical `DIAMOND 2.2.9` and `MMseqs2` rows come from the earlier 32-core campaign (reporting Mean RAM across the 4 tasks). Separate same-host testing measured 6.98× lower 4-CDS wall time vs. DIAMOND `--ultra -F 15`.*

| Method (32t CPU) | Sulfolobus wall (s) | Sulfolobus disc | Synech. 300bp wall (s) | Synech. 300bp disc | Synech. 5% fs wall (s) | Synech. 5% fs disc | M. pneum. C4 wall (s) | M. pneum. C4 disc | Mean wall (s) | RAM (MB) | Mean disc@1e-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PARALLAX v0.19.0 --fast (32t CPU)** | **16.13** | **0.6016** | **4.23** | **0.5310** | **8.68** | **0.5190** | **7.55** | **0.5622** | **9.15** | **696.9** | **0.5534** |
| PARALLAX v0.18.0 --fast (32t CPU, paired) | 10.18 | 0.5844 | 2.50 | 0.5080 | 4.08 | 0.4740 | 4.40 | 0.5428 | 5.26 | 660.8 | 0.5273 |
| DIAMOND 2.2.9 `--fast` | 2.44 | 0.4027 | 1.91 | 0.3260 | 2.17 | 0.1950 | 2.48 | 0.3854 | 2.25 | 760.5 | 0.3273 |
| DIAMOND 2.2.9 `--sensitive` | 13.74 | 0.5783 | 11.01 | 0.5050 | 11.22 | 0.3070 | 11.88 | 0.5359 | 11.96 | 817.5 | 0.4815 |
| MMseqs2 `-s 7.5` (`lcl\|` restored) | 15.61 | 0.5844 | 6.90 | 0.5170 | 15.93 | 0.3230 | 11.11 | 0.5359 | 12.39 | 2922.4 | 0.4901 |
| DIAMOND 2.2.9 `--sensitive -F 15` | 16.07 | 0.5939 | 11.10 | 0.5110 | 14.24 | 0.4620 | 14.35 | 0.5470 | 13.94 | 822.6 | 0.5285 |
| DIAMOND 2.2.9 `--ultra-sensitive` | 44.48 | 0.5874 | 26.10 | 0.5150 | 34.18 | 0.3080 | 35.88 | 0.5442 | 35.16 | 2205.9 | 0.4887 |
| DIAMOND 2.2.9 `--ultra -F 15` | 95.47 | 0.6098 | 39.65 | 0.5200 | 66.08 | 0.4810 | 64.16 | 0.5608 | 66.34 | 2232.0 | 0.5429 |

*33,333-read 150-nt stress on the exact same 558,661 Swiss-Prot proteins (3× warm alternating 32-thread medians): `PARALLAX v0.19.0 --fast` finds **13,077** reads@1e-5 in 64.69 s (875.3 MB RAM), `DIAMOND 2.1.3 --ultra-sensitive -F 15` finds 12,589 reads in 52.64 s (2521.2 MB), `DIAMOND 2.1.3 --ultra-sensitive` finds 12,138 reads in 49.01 s (2504.1 MB), `DIAMOND 2.1.3 --sensitive` finds 12,064 reads in 17.16 s (1003.9 MB), and `PARALLAX v0.18.0 --fast` finds 11,906 reads in 35.42 s (2839.5 MB).*

*`--fast` structural superfamily AUC1 / F1@1e-3 (5× warm 32t, zero GPU, 0 strict decoys@1e-5): SCOPe40 0.2157 / 0.8335 (DIAMOND ultra F1 0.8448, MMseqs2 0.8317), CATH40 `blastp` 0.2263 / 0.8202 (0.8438 / 0.8275), CATH40 `blastx` 0.2294 / 0.8318 (0.8514 / 0.8275), 300 bp 0.1868 / 0.7735 (0.8028 / 0.7716), 150 bp 0.0952 / 0.5044 (0.5583 / 0.5174), 5% fs 0.1070 / **0.6675** (0.5841 / 0.2948).*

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

1. **Structural–Evolutionary Mode (`esm3di.py`, `dp.py`, `prefilter.py`, `evalue.py`):** Frozen ProstT5-24L (group-32 `int8`, bitwise-verified bfloat16 T5 + `rms1024`) emits soft-3Di profiles, 3-bit confidence, and 2 B/res RVQ PSSMs into block-sharded mmap `.pxdb` stores (5 B/res + 64 B/target PQ-64), with Karlin–Altschul stationary `pi_0` local 3Di compositional bias (`libparallax_arrays` ABI v5), IEEE-754 float32 frameshift DP, aligned-footprint 3Di profile refinement (`-n 2`), and 3-layer MGF + reverse-target E-values.
2. **Fast CPU Mode (`fast_cpu.py`, `csrc/parallax_seqcpu.cpp`, ABI v8):** Runs a 7-projective-line spaced-seed prefilter (`FAST_N_SHAPES = 7`: 4 exact residues plus a 12-residue context check, no two-hit diagonal window), banded ±48-AA frameshift Gotoh DP (`FAST_GO = 11`, `FAST_GE = 1`, `FAST_FS = 11`), runtime CPUID AVX2 striped SW (bit-identical scalar fallback), and projective ancestral-evidence reconstruction over a fixed top-128 candidate panel with conservative two-sided likelihood ratios (`min(lr1, lr2)`) calibrated in `alp_fast_b62.json` (`sequence_b62_projective_excess`).
3. **Prebuilt Databases (`_download_db.py`):** Stdlib-only downloader supporting GitHub Releases and future multi-part Hugging Face Hub archives, enforcing streaming SHA-256 verification, HTTP Range resume, strict pre-extraction path-traversal / symlink / hardlink rejection, and atomic directory promotion.

<details>
<summary>Fixed Algorithmic Constants Audit (Open Empirical Constants)</summary>

- **Default ProstT5 mode (1 open sensitive constant; 3 legacy constants retired in v0.17.0–v0.19.0):** In v0.19.0, the 3Di composition-bias floor (−0.60 / 0.95 / 20) was replaced by the Karlin–Altschul stationary equilibrium mean `mu_0 = -0.613987`, flat scaling `alpha_0 = 1.0`, and half-width `round(2 * exp(H(pi_0))) = 23` (twice the effective number of 3Di states, where the chosen **window multiplier `2.0`** is open and sensitive: 0.5×/1×/2× sweep moves role-swap false queries@0.1 from 65 to 94 to 121 and CATH40 `blastp` AUC1 from 0.5929 to 0.6041 to 0.6091). The AA Bartlett hinge (2.05 nats) and repeat scale/lag (14.0 / 8) were replaced in v0.17.0 by the Andrews AR(1) plug-in bandwidth Fejer–Bartlett long-run variance (`tau_LR`), and `same_gene_span` (15,000 nt) was replaced in v0.16.0 by the RVQ-aware Gotoh positivity bound (`gotoh_nt_per_target_aa`). `univ_pq_fr_v12.npz`, `c_cal = 0.6901`, and `w_3di_max = 0.7212` are calibration-derived (`dev_sprot50k`, zero-leakage filtered). Surviving fixed default retrieval, prefilter, and iterative-profile constants: `SPARSE_TOP_K = 128`, `blastp` dense cap 256, sub-window budget `2 × SPARSE_TOP_K` with floor 8, ungapped prefilter minimum score `4.2` (`MIN_UNGAPPED_SCORE`), ungapped X-drop `5.5` (`engine.py`), prefilter screening parameters `2.8`, `60`, `180`, `0.65`, `2.0`, `3`, `9` (`prefilter.py`), iterative profile working seed cutoff `max(1e-3, E_inc)` and working cap `k = 500` (`modes.py`/`engine.py`), `MAX_PROFILE_SEEDS = 32`, seed bounding-box padding of 8 AA (24 nt on `blastx` queries), 50% duplicate-seed overlap rule (`_iterative.py`), and the 1.5 GiB CUDA traceback scratch cap (`dp.py`). `LAM_3DI_JOINT = 0.4127` is derived analytically from `BLOSUM62_NATS` and `MAT3DI_NATS` under `AA_BG_PROBS` and uniform 20-state 3Di reference background.
- **Fast CPU mode (`--fast`, 3 open sensitive constants + `FAST_N_SHAPES = 7`; 8 legacy constants retired in v0.19.0):** Open sensitive `--fast` constants: (1) ungapped prefilter threshold **`FAST_MIN_UNGAP = 31`** (0.5×/1×/2× sweep moves CATH40 `blastx` AUC1 0.2294 / 0.2294 / 0.1930 and frameshift AUC1 0.0537 / 0.0537 / 0.0285), (2) fixed donor panel size **`FAST_TOP_K = 128`** (0.5×/1×/2× sweep moves CATH40 `blastx` AUC1 0.2244 / 0.2294 / 0.2322), and (3) BLOSUM62 affine gap/frameshift costs **`FAST_GO = 11`, `FAST_GE = 1`, `FAST_FS = 11`** (stop −4), alongside the 7 projective lines **`FAST_N_SHAPES = 7`** (4 exact residues + 12-residue context check; no two-hit diagonal window; `FAST_DIAG_WIN = 48` is retained only for backward-compatibility ABI callers). `alp_fast_b62.json` is calibration-derived under `"method": "sequence_b62_projective_excess"`. Surviving flat/structural `--fast` constants: X-drop 16 (flat), half-band 48, and DNA overlapping windows 12,000 nt / 9,000 nt stride (proteins un-windowed).
- **Total open sensitive empirical constants across all modes:** 4 (`3Di comp_bias window multiplier = 2.0`, `FAST_MIN_UNGAP = 31`, `FAST_TOP_K = 128`, and `--fast` gap/frameshift costs `11/1/11`, alongside `FAST_N_SHAPES = 7`).

</details>

---

## Known Limitations & Honest Tradeoffs

- **Fast CPU vs. Full Structural Mode:** `--fast` is sequence-only (BLOSUM62 + projective ancestral evidence). It beats DIAMOND `--ultra -F 15` on 4-CDS discovery (0.5534 vs. 0.5429) and structural superfamily AUC1 (CATH40 `blastp` 0.2263 vs. 0.2158; CATH40 `blastx` 0.2294 vs. 0.2254), while trailing DIAMOND `--ultra` on non-frameshift fixed-threshold `F1@1e-3`; for deep twilight-zone structural homology (CATH40 `blastp` 0.6036, SCOPe40 0.6379), use default ProstT5 mode.
- **Fast CPU E-Value Semantics, Loose Small-DB Calibration & Short-Read Throughput:** `--fast` E-values are database-relative (calibrated conditional on the fixed top-128 candidate panel, so adding or removing homologs in the target database can shift E-values while `-k` stays strictly invariant). On small reversed databases, loose `--fast` E-values at E ≤ 0.1 run 1.3×–1.6× nominal (95 → 127 `blastp` and 108 → 134 `blastx` vs. 95 expected on 2k reversed proteins; 225 → 307 vs. 190 expected on reversed DNA vs. 5k proteins; ≤ 2 at E ≤ 1e-3 and 0 at E ≤ 1e-5). On 33,333 simulated 150-nt reads against the exact same 558,661 Swiss-Prot proteins, `--fast` finds **13,077** reads in 64.69 s at 875.3 MB RAM — ahead of `DIAMOND 2.1.3 --ultra-sensitive -F 15` (12,589 reads, 52.64 s, 2521.2 MB) and `DIAMOND 2.1.3 --sensitive` (12,064 reads, 17.16 s, 1003.9 MB).
- **Pre-v0.19 `.pxdb` Open-Time `t_bias` Recomputation:** Opening an untouched pre-v0.19 `.pxdb` index (including the downloadable Swiss-Prot index) transparently recomputes `t_bias` in memory on open (~0.3 s at 32 threads / ~2.3 s at 4 threads) for 100% SHA-256 bit-exact parity; re-running `parallax makedb` writes `t_bias_model = "ka_pi0_v1"` to disk and avoids open-time recomputation.
- **Fast CPU Platform & Option Scope:** On Linux, `--fast` uses OpenMP multi-threading; on macOS, `--fast` runs single-threaded. `--max-hsps` and `--resume` apply to default mode only, and `tblastn`/`tblastx --fast` emit one best HSP per pair. Custom `cal` dicts passed to `fast_search` must carry `"method": "sequence_b62_projective_excess"` (legacy v0.18.0 calibration dicts raise `ValueError`).
- **Fast CPU Contigs, Memory & Repeats:** Query streaming bounds RAM across records (not within one giant chromosome), `-k` caps hits per query record, DNA queries > 12 kb window at 12 kb / 9 kb stride (splitting genes > 1,000 aa across window edges; revcomp parity holds up to 12 kb; proteins align unclipped), and long shared homopolymers (e.g. 60-aa poly-Q) can shadow a single seed anchor.
- **Multi-Block Sharding (`--fast`):** Target-shuffle and 1-block vs. 4-block invariance are SHA-256 exact at matching block layouts.
- **Iterative `-e` / `-k` Invariance Scope (`-n` accepts `1` or `2`):** Pass-1 seed selection, profiles, and shared hit E-values are invariant for all `-k <= 500` (0 E-value changes between `-k 50` and `-k 500` on both `blastp` and `blastx`) and `-e >= 1e-3` (0 gained hits and max ≤ 0.002 decades between `-e 1e-3` and `-e 10`, alongside 24 of 40,886 `blastp` and 27 of 39,248 `blastx` boundary losses). Above `-k 500`, the adaptive prefilter widens its Pass-1 candidate ceiling to `k_cap = max(128, k)`.
- **Encoder Training Overlap:** ProstT5-24L was pretrained on UniRef50 and AlphaFoldDB (identical to Foldseek-ProstT5).

---

## Citation

```bibtex
@software{tarashansky2026parallax,
  author  = {Tarashansky, Alexander},
  title   = {PARALLAX: Zero-Tuning Structural-Evolutionary Sequence Alignment},
  year    = {2026},
  version = {0.19.0},
  url     = {https://github.com/openevidence/parallax},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
