# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.18.0-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.18.0)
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

## What's New in v0.18.0

- **Zero-Knob Aligned-Footprint 3Di Profile Refinement (`-n 2` default, `-n 1` single-pass):** Default `blastp` and `blastx` now refine query 3Di profiles over aligned Pass-1 homolog footprints using true Henikoff (1994) AA sequence weights, MGF-calibrated Bayesian log-odds mixing (`beta = LAM_3DI_JOINT = 0.4127`, derived from `BLOSUM62_NATS` and `MAT3DI_NATS` under `AA_BG_PROBS` and uniform 20-state 3Di reference background), posterior-mode `argmax(p_mix)` state selection, per-locus isolation, smooth weight-aware seed floors, and full 2-round Bonferroni charging (`min(2*E1, max(2*E2, g_floor))`).
- **Higher Remote Homology Across All 6 Structural Suites With Fewer Wrong-Fold Hits:** On paired 3× warm H100 medians vs. v0.17.0, superfamily AUC1 rises across every suite while wrong-fold hits at E ≤ 1e-3 drop on full-length benchmarks: SCOPe40 `blastp` 0.6241 → 0.6342 (+1.01 pp, wrong-fold 881 → 771), CATH40 `blastp` 0.5904 → 0.5983 (+0.79 pp, wrong-fold 1,008 → 960), CATH40 `blastx` 0.5533 → 0.5712 (+1.79 pp, decoys@1e-5 3 → 2, wrong-fold 910 → 841), CATH40 300 bp strict non-self 0.3913 → 0.4258 (+3.45 pp; 0.4372 with source protein in DB), CATH40 150 bp strict non-self 0.1460 → 0.1647 (+1.87 pp; 0.1848 with source protein in DB), and CATH40 5% frameshift strict non-self 0.1985 → 0.2252 (+2.67 pp; 0.2574 with source protein in DB).
- **2.4×–3.9× Faster DNA Encoding & 2.45× Faster 300 bp Alignment With Lower VRAM on All 13 GPU Workloads:** Whole-frame shadow-ORF pruning cuts ProstT5 encoding time 3.85× on *Sulfolobus* (21.53 → 5.59 s), 2.65× on *M. pneumoniae* (8.35 → 3.15 s), and 2.31× on CATH40 `blastx` (5.30 → 2.30 s). Fixing a long-target SM-occupancy bottleneck in transposed DP cuts *Synechocystis* 300 bp alignment 2.45× (1.710 → 0.697 s). Zero-copy aliased fused-QKV weights and a 1.5 GiB CUDA traceback scratch cap cut peak GPU allocated VRAM on every workload (-0.55 to -6.13 GB; *Sulfolobus* 16.82 → 11.43 GB allocated, 34.13 → 16.62 GB reserved), keeping peak allocated VRAM ≤ 12.54 GB even on an 80 GB H100.
- **Bit-Exact GPU Box-Column Traceback & Full-Size Invariance (`NATIVE_ABI_VERSION = 16`, `ARRAYS_ABI_VERSION = 4`):** Moves aligned-footprint column traceback onto a warp-parallel CUDA kernel with exact sequential IEEE-754 Gotoh horizontal gap recurrence (0 differences across 55,142 real boxes vs. CPU), guards all C++/CUDA/Numba 3Di sentinel-20 (`< 20`) sites (verified under live ASan+UBSan and Python bounds-checked tests), and fixes phase-symmetric multi-frame Joint-MGF pooling (`cath40_bx → rev2k` FPs cut 88/5 → 71/3; `hg38` 5k FPs cut 17 → 15). Full-size 68,706-target CATH40 and 30,178-target SCOPe40 runs (including 7,541-query 4.96 Mnt multi-chunk `blastx`) show 0 gained / 0 lost at E ≤ 1e-3 across 1-block vs. 4-block and 0 gained / 0 lost / 0 E-value changes at E ≤ 1e-3 under full target-row permutation.
- **Honest Two-Pass Tradeoffs:** Running 2 iterations by default increases total wall time on 10k × 558k Swiss-Prot (34.13 → 59.22 s, 168.9 q/s; `-n 1` matches v0.17.0 at 34.77 s) and CDS wall times (*Sulfolobus* 46.74 → 63.36 s), raises peak host RAM from 9,676 MB to 11,058 MB, shifts 7 coding-frame boundary hits across *Sulfolobus* (1,570 → 1,565) and *M. pneumoniae* (434 → 432 of 724), and increases wrong-fold hits at E ≤ 1e-3 by +3 on CATH40 300 bp (116 → 119) and 5% fs (22 → 25) and +1 decoy@1e-3 on SCOPe40 (2 → 3) and CATH40 `blastp` (10 → 11). `--fast` CPU mode stays at exact hit parity with v0.17.0.

### Highlights from v0.17.0

- **1.87× Faster Large-Scale GPU Search (312.2 q/s on 10k × 558k Swiss-Prot):** Transposed-wavefront FP32 CUDA Gotoh, one-pass traceback, fused-QKV attention, L2-tiled prefiltering, and OpenMP TSV emission cut warm-cache 10,000-query wall time from 60.08 s to 32.06 s (3× alternating H100 medians vs. v0.16.1).
- **~2× Faster Structural Search & 1.26 GB Lower Host RAM:** Warm H100 medians drop from 3.47 s to 1.74 s on SCOPe40 (1.99×), 3.08 s to 1.56 s on CATH40 `blastp` (1.97×), 21.71 s to 10.64 s on Dev EVE alignment (2.04×), and 10,785 MB to 9,523 MB peak host RAM (-11.7%); peak GPU VRAM rises to 15.62 GB (vs. 10.32 GB) on *Sulfolobus* vs. 558k, and *Synechocystis* 300 bp alignment shifts from 0.63 to 1.70 s (overall 7.93 to 8.00 s, 0.99×).
- **Fejer-Bartlett `tau_LR` & Karlin-Altschul R11 Seeding (7 → 2 Open Empirical Constants):** Retires 5 empirical thresholds using an Andrews AR(1) plug-in bandwidth Fejer-Bartlett estimator and Karlin-Altschul zero-LLR seed bounds, cutting 558k tandem-repeat false hits from 265 to 1 (full-length, 187 to 0 at E ≤ 1e-5) and 19 to 0 (150 bp).
- **Short-Read E-Value Calibration & CDS Hits:** Fejer-Bartlett `tau_LR` yields less conservative short-read E-values, raising fixed-cutoff CATH40 150 bp F1@1e-3 by +2.17 pp (0.5714 to 0.5931) and adding +13 hits at E ≤ 1e-5 across the 4-organism CDS panel (3,078 to 3,091), while 150 bp ranking (SF AUC1) shifts slightly (0.1473 to 0.1460) and loose E ≤ 0.1 75–150 nt null hits rise 1.5×–2.2× (staying conservative at ≤ 4.4% vs. 9.5% nominal, 0 at E ≤ 1e-5).
- **Faster `--fast` Repeat Handling & 14.4% Less CPU RAM (`libparallax_seqcpu` ABI v7):** In 5× warm alternating 32-thread AVX-512 runs, lossless exact query deduplication speeds up poly-G repeats 4.36× (14.07 to 3.23 s), SCOPe40 1.08× (0.375 to 0.347 s), keeps 4-CDS mean (4.633 to 4.551 s, 1.02× within run-to-run noise) and CATH40 `blastp` (0.622 to 0.627 s) at parity, and cuts peak RAM from 812.5 MB to 695.1 MB.
- **Global Multi-Block Merging & Adaptive Extension (`NATIVE_ABI_VERSION = 14`):** Shares global 3Di counts, seed frequency masks, deterministic tie-breaking, and global adaptive candidate extension up to `-k` across blocks (480/480 homologs and Jaccard 1.000000 across 1b vs. 4b; cuts re-indexed 45k-AA GPU block drifts 7.5×–9.3×, `blastp` Jaccard 1.000, multi-chunk `blastx` Jaccard 0.989).

### Highlights from v0.16.0

- **Universal PQ-64 Fold-Manifold Whitening & 3-Channel Harmonic Corroboration:** Adds a zero-retraining Fisher-Rao midpoint whitener (`univ_pq_fr_v12.npz`) and a third corroborated E-value channel (`min(E_evo, E_J_local, E_J_corrob)`, Bonferroni M=3 in `libparallax_arrays` ABI v2) with zero `.pxdb` format changes. Remote superfamily AUC1 jumps to 0.5908 on CATH40 `blastp` (+3.95 pp), 0.5531 on CATH40 `blastx` (+3.39 pp), 0.3930 on 300 bp (+2.69 pp), and 0.6244 on SCOPe40 2.08 (+3.39 pp vs. v0.15.1 0.5905, +4.11 pp over Foldseek-ProstT5).
- **Held-Out Fold & Viral-Fossil Gains With Tight Null Control:** Held-out Blind-1 jumps to 0.7172 (`blastp`, +2.68 pp) and 0.6655 (`blastx`, +1.23 pp); Dev EVE trims false positives from 5 to 4 (0.7018 to 0.5614 FP/Mb) at 74/75 recall (vs. 75/75), and Blind-2 EVE holds 21/25 recall (0.9115 AUPRC / 0.00 FP/Mb). Every null stays at or below v0.15.1 at E ≤ 0.1 (`RS_bp` 95, `RS_bx` 86, long queries ≥1,000 AA 39 vs. 42, tiny 100-target DB 50 vs. 76, 5,000q adversarial 25 vs. 38, all 10 standard nulls 0 at E ≤ 1e-5).
- **Universal PQ-64 Codebook (`pq_centroids_univ`):** Bundles a universal PQ-64 codebook inside `univ_pq_fr_v12.npz` so `makedb` skips per-database k-means while staying backward-compatible with prebuilt v0.13.0 Swiss-Prot `.pxdb` indexes (extended in v0.17.0 with global multi-block merging and adaptive extension).
- **2-Level Sub-Linear Checkpoint Traceback & Exact Gotoh Gene-Span Bound:** Replaces the O(L_q × L_t) traceback matrix with a 2-level Griewank checkpoint pass (1-pass fast path for ≤2,048 query rows, 16 MiB shrink-back, 22× less memory on Titin-scale alignments, bit-exact across 168k+ pairs) and retires the hardcoded 15 kb `same_gene_span` constant via the exact RVQ-aware Gotoh positivity bound (single-alignment coverage on synthetic 7,096-AA and 18,000-AA coding sequences jumps from 27–33% to 100%).
- **`--fast` CPU Mode (PR #27) & Bounded Structural Chunking:** Keeps `blastx`/`blastp --fast` (ABI v6) 100% SHA-256 bit-exact to v0.15.1 (5.66 s mean / 510.9 MB RAM at 32t) while incorporating PR #27's unrounded E-value rescaling and ranking in `tblastn`/`tblastx --fast`; 3 Mbp structural query chunking in both CLI (`parallax blastx`) and Python API keeps Dev EVE peak host RAM at 6.97 GB (vs. 6.99 GB in v0.15.1).

## Benchmarks at a Glance

![PARALLAX v0.16.0 Master Benchmarks](figures/fig_master_benchmarks_v0160.png)

Default PARALLAX v0.16.0 ran on 1× NVIDIA H100 GPU + 16–32 CPU threads (paired in the same container against v0.15.1). `PARALLAX --fast`, **DIAMOND 2.2.9**, and **MMseqs2** ran head-to-head on one 32-core x86-64 AVX2 CPU host (10× interleaved medians for PARALLAX, 3× for incumbents, zero GPU); **Foldseek-ProstT5** ran on 1× H100. Paired v0.17.0 vs. v0.18.0 results are recorded in [benchmarks/v0180_paired_summary.json](benchmarks/v0180_paired_summary.json) (prior v0.16.0 tables below are retained for historical comparison).

### Default Structural Mode: Same-Container Warm Alternating H100 Comparison (v0.17.0 vs. v0.18.0)

*3× alternating interleaved warm-cache medians (`old, new, new, old, old, new`) on 1× NVIDIA H100 80GB after explicit OS page-cache warmup ([benchmarks/v0180_paired_summary.json](benchmarks/v0180_paired_summary.json)). Short-read and frameshift CATH40 rows report strict non-self (`exclude_self_seeds=True`) SF AUC1 and F1@1e-3 first, with default source-protein-in-DB values in parentheses.*

| Benchmark (1× NVIDIA H100 80GB, warm 3× median) | v0.17.0 Wall / VRAM | **v0.18.0 Wall / VRAM** | VRAM Delta | v0.17.0 SF / F1@1e-3 (or Hits@1e-5) | **v0.18.0 SF / F1@1e-3 (or Hits@1e-5)** |
|---|---:|---:|---:|---:|---:|
| **10,000q `blastp` vs. 558k Swiss-Prot** | 34.13 s / 13.14 GB | **59.22 s / 12.54 GB** | **-0.60 GB** | 293.0 q/s *(1-pass)* | **168.9 q/s** *(2-pass; `-n 1`: 34.77 s)* |
| **SCOPe40 2.08 `blastp`** (1,000q → 22,422t) | 1.67 s / 7.82 GB | **2.80 s / 7.21 GB** | **-0.61 GB** | 0.6241 / 0.9264 | **0.6342 / 0.9264** |
| **CATH40 `blastp`** (1,000q → 68,706t) | 1.59 s / 7.68 GB | **2.71 s / 7.07 GB** | **-0.61 GB** | 0.5904 / 0.9257 | **0.5983 / 0.9257** |
| **CATH40 `blastx` Full** (1,000q) | 7.84 s / 7.88 GB | **8.11 s / 7.00 GB** | **-0.88 GB** | 0.5533 / 0.9252 | **0.5712 / 0.9241** |
| **CATH40 `blastx` 300 bp** (1,000q) | 4.19 s / 5.60 GB | **5.70 s / 5.05 GB** | **-0.55 GB** | 0.3913 / 0.8608 | **0.4258 / 0.8602** *(0.4372 / 0.8608)* |
| **CATH40 `blastx` 150 bp** (1,000q) | 2.29 s / 5.63 GB | **3.08 s / 5.03 GB** | **-0.60 GB** | 0.1460 / 0.5931 | **0.1647 / 0.5931** *(0.1848 / 0.5818)* |
| **CATH40 `blastx` ONT 5% fs** (500q) | 3.73 s / 7.84 GB | **4.58 s / 7.24 GB** | **-0.60 GB** | 0.1985 / 0.6965 | **0.2252 / 0.6965** *(0.2574 / 0.6997)* |
| ***Sulfolobus* CDS vs. 558k** (2,317q) | 46.74 s / 16.82 GB | **63.36 s / 11.43 GB** | **-5.39 GB** | 1,570 (0.6776) | **1,565 (0.6754)** |
| ***Synechocystis* 300 bp vs. 558k** (1,000q) | 9.20 s / 11.06 GB | **10.52 s / 10.45 GB** | **-0.61 GB** | 546 (0.5460) | **546 (0.5460)** |
| ***Synechocystis* 5% fs vs. 558k** (1,000q) | 21.51 s / 16.62 GB | **32.13 s / 10.49 GB** | **-6.13 GB** | 541 (0.5410) | **541 (0.5410)** |
| ***M. pneumoniae* Code 4 vs. 558k** (724q) | 18.32 s / 13.23 GB | **24.49 s / 10.83 GB** | **-2.40 GB** | 434 (0.5994) | **432 (0.5967)** |
| **Dev EVE Contigs** (1,500q → 4,542t) | 116.08 s / 8.08 GB | **117.86 s / 7.48 GB** | **-0.60 GB** | 0.2585 / 0.1867 / 4 FP | **0.2573 / 0.1867 / 4 FP** |
| **5,000-Protein `makedb`** | 7.62 s / 7.68 GB | **7.57 s / 7.08 GB** | **-0.60 GB** | 656.3 seq/s | **660.8 seq/s** |
| **Peak Host RAM (`VmHWM`)** | 9,676.2 MB | **11,058.2 MB** | +14.3% | — | **+1,382.0 MB** |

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

1. **Structural–Evolutionary Mode (`esm3di.py`, `dp.py`, `prefilter.py`, `evalue.py`):** Frozen ProstT5-24L (group-32 `int8`, bitwise-verified bfloat16 T5 + `rms1024`) emits soft-3Di profiles, 3-bit confidence, and 2 B/res RVQ PSSMs into block-sharded mmap `.pxdb` stores (5 B/res + 64 B/target PQ-64), paired with IEEE-754 float32 frameshift DP and 3-layer MGF + reverse-target E-values.
2. **Fast CPU Mode (`fast_cpu.py`, `csrc/parallax_seqcpu.cpp`):** Runs a 6-shape R11 weight-7 spaced-seed prefilter with compact-address inline packing, near-lossless collision-free same-diagonal deduplication, 1-shape-at-a-time seed-table reuse, and adaptive L2-resident Bloom filtering, banded ±48-AA frameshift Gotoh DP, runtime CPUID AVX2 striped SW (bit-identical scalar fallback), two-sided BLOSUM62 Layer-2 MGF, and Layer-3 reverse-target E-values (`alp_fast_b62.json`).
3. **Prebuilt Databases (`_download_db.py`):** Stdlib-only downloader supporting GitHub Releases and future multi-part Hugging Face Hub archives, enforcing streaming SHA-256 verification, HTTP Range resume, strict pre-extraction path-traversal / symlink / hardlink rejection, and atomic directory promotion.

<details>
<summary>Fixed Algorithmic Constants Audit (Open Empirical Constants)</summary>

- **Default ProstT5 mode (1 open empirical constant; 2 retired in v0.17.0):** 3Di composition-bias floor (−0.60 / 0.95 / 20). The AA Bartlett hinge (2.05 nats) and repeat scale/lag (14.0 / 8) were replaced in v0.17.0 by the Andrews AR(1) plug-in bandwidth Fejer-Bartlett long-run variance (`tau_LR`), and `same_gene_span` (15,000 nt) was replaced in v0.16.0 by the RVQ-aware Gotoh positivity bound (`gotoh_nt_per_target_aa`). `univ_pq_fr_v12.npz`, `c_cal = 0.6901`, and `w_3di_max = 0.7212` are calibration-derived (`dev_sprot50k`, zero-leakage filtered). Surviving fixed default retrieval & prefilter budgets verified smooth across 0.5×–2× sweeps (extended adaptively up to `-k` on both 1-block and multi-block databases): `SPARSE_TOP_K = 128`, `blastp` dense cap 256, sub-window budget `2 × SPARSE_TOP_K` with floor 8, and ungapped prefilter minimum score `4.2` (`MIN_UNGAPPED_SCORE`). Additional fixed default prefilter and iterative-profile constants not perturbed in the 0.5×–2× sweep: ungapped X-drop `5.5` (`engine.py`), prefilter screening parameters `2.8`, `60`, `180`, `0.65`, `2.0`, `3`, `9` (`prefilter.py`), iterative profile working seed cutoff `max(1e-3, E_inc)` and working cap `k = 500` (`modes.py`/`engine.py`), `MAX_PROFILE_SEEDS = 32`, seed bounding-box padding of 8 AA (24 nt on `blastx` queries), and the 50% duplicate-seed overlap rule (`_iterative.py`), plus the 1.5 GiB CUDA traceback scratch cap (`dp.py`). `LAM_3DI_JOINT = 0.4127` is derived analytically as `alpha * lam_ref` from `BLOSUM62_NATS` and `MAT3DI_NATS` under `AA_BG_PROBS` and uniform 20-state 3Di reference background.
- **Fast CPU mode (`--fast`, 1 open sensitive prefilter knob; 3 retired in v0.17.0):** `FAST_N_SHAPES = 6`. In v0.17.0, `S7_WEAK`, `S7_SINGLE`, and `FAST_MIN_UNGAP` were retired and replaced by the Karlin-Altschul zero-log-odds R11 seed boundary (`derive_r11_zero_llr_seed_score`); `alp_fast_b62.json` is calibration-derived via conditional Gumbel MLE. Surviving flat/structural `--fast` constants: BLOSUM62 (11, 1, F=15, stop −4), two-hit diagonal window `FAST_DIAG_WIN = 48` AA (flat 24–96), X-drop 16 (flat), base shortlist 128 (extended via Karlin–Altschul ungapped E-values to `-k`), half-band 48, DNA overlapping windows 12,000 nt / 9,000 nt stride (proteins un-windowed), and Layer-2 pre-screen 1.25×.
- **Total open empirical constants across all modes:** 2 (down from 7 in v0.16.1).

</details>

---

## Known Limitations & Honest Tradeoffs

- **Fast CPU vs. Full Structural Mode:** `--fast` is sequence-only (BLOSUM62). Excluding frameshifts, 3-task CDS discovery is 0.5451 vs. 0.5397 (DIAMOND `--sensitive`), 0.5457 (MMseqs2), and 0.5506 (DIAMOND `--sensitive -F 15`); for twilight-zone structural homology (CATH40 0.154 vs. 0.591), use default ProstT5 mode.
- **Fast CPU Platform & Option Scope:** On Linux, `--fast` uses OpenMP multi-threading; on macOS, `--fast` runs single-threaded. `--max-hsps` and `--resume` apply to default mode only, and `tblastn`/`tblastx --fast` emit one best HSP per pair.
- **Large `tblastn --fast` Queries:** Querying thousands of proteins against one long contig can drop a protein's only hit beyond the 128-target per-window shortlist (measured in v0.14.0 as 292 of 303 retained in a 20,000-protein query).
- **Fast CPU Contigs, Memory & Repeats:** Query streaming bounds RAM across records (not within one giant chromosome), `-k` caps hits per query record, DNA queries > 12 kb window at 12 kb / 9 kb stride (splitting genes > 1,000 aa across window edges; revcomp parity holds up to 12 kb; proteins align unclipped), and long shared homopolymers (e.g. 60-aa poly-Q) can shadow a single seed anchor.
- **Multi-Block Sharding (`--fast`):** Target-shuffle invariance is SHA-256 exact for both 1-block and multi-block indexes at matching block layouts; changing block count can vary secondary candidate ranks because base shortlists form per block.
- **Iterative `-e` / `-k` Invariance Scope (`-n` accepts `1` or `2`):** Pass-1 seed selection, profiles, and shared hit E-values are invariant for all `-k <= 500` (0 E-value changes between `-k 50` and `-k 500` on both `blastp` and `blastx`, improving on v0.17.0's 6 `blastx` shifts) and `-e >= 1e-3` (0 gained hits and max ≤ 0.002 decades between `-e 1e-3` and `-e 10`, alongside 24 of 40,886 `blastp` vs. 25 in v0.17.0 and 27 of 39,248 `blastx` vs. 21 in v0.17.0 boundary losses). Above `-k 500`, the adaptive prefilter widens its Pass-1 candidate ceiling to `k_cap = max(128, k)`, allowing additional candidates to enter seed selection on very large superfamilies.
- **Encoder Training Overlap & Default-Mode Notes:** ProstT5-24L was pretrained on UniRef50 and AlphaFoldDB (identical to Foldseek-ProstT5). Default ProstT5 mode adds PQ-64 Fold-Manifold 3-channel corroboration and 2-level Griewank checkpoint traceback in v0.16.0; `blastx`/`blastp --fast` stays 100% SHA-256 bit-exact to v0.15.1 while `tblastn`/`tblastx --fast` includes PR #27's unrounded E-value ranking (see [CHANGELOG.md](CHANGELOG.md)).

---

## Citation

```bibtex
@software{tarashansky2026parallax,
  author  = {Tarashansky, Alexander},
  title   = {PARALLAX: Zero-Tuning Structural-Evolutionary Sequence Alignment},
  year    = {2026},
  version = {0.18.0},
  url     = {https://github.com/openevidence/parallax},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
