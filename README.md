# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

&nbsp; Python 3.10+ · [Release v1.5.0](https://github.com/openevidence/parallax/releases/tag/v1.5.0) · [Changelog](CHANGELOG.md)

**PARALLAX** finds remote evolutionary and structural homologs directly from protein or raw DNA sequences—including short reads and frameshifted long reads—with zero dataset-specific tuning. One default covers `blastp`, `blastx`, `tblastn`, and `tblastx` with standard BLAST tabular (`--outfmt 6`) and `--outfmt a3m` output, alongside a pure-CPU `--fast` mode that needs no GPU or neural runtime.

---

## Performance at a Glance

![PARALLAX Benchmark Comparison](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig_parallax_benchmarks.png)

- **Ahead of Foldseek across every mode:** On matched H100 benchmarks against Foldseek-ProstT5 at default `-s 9.5`, PARALLAX (`-n 2` default) leads by +10.5 points on SCOPe40 and +11.6 points on CATH40 with 50× fewer reversed protein decoys (3 vs. 151 at E ≤ 1e-3; 0 vs. 23 at E ≤ 1e-5), 2.3× faster cold end-to-end search from raw FASTA (6.5 s vs. 15.0 s), and 6× faster target database indexing (32–62 s vs. 196–391 s). Single-pass PARALLAX (`-n 1`: 0.680 / 0.638 in 4.0 s) still leads Foldseek `-s 9.5`, `--gpu 1` (0.589 / 0.536), ModernProst (0.593 / 0.535), and 2-pass Foldseek (0.575 / 0.534, where decoys rise to 243 and 292).
- **Translated DNA and frameshifts:** On CATH40 5%-frameshifted DNA, PARALLAX leads `DIAMOND --ultra-sensitive -F 15` by 6.8× (0.609 vs. 0.090; 60× over default DIAMOND) and leads all sequence aligners on full-length DNA, 300-bp reads, and 150-bp reads.
- **Strict low-identity generalization:** Across six family-disjoint benchmarks restricted to at most 30% sequence identity, PARALLAX averages 0.545 superfamily AUC1 (0.709 top-hit F1) with two decoy hits across six thousand queries.
- **Real genome annotation:** Searching 2,317 archaeal *Sulfolobus* coding sequences against 558,661 Swiss-Prot proteins finds 1,637 annotated genes at strict significance (+224 over DIAMOND ultra-sensitive frameshift mode) in 2.3 minutes on one H100.
- **Pure-CPU option (`--fast`):** Runs in portable C++ with zero GPU or PyTorch import. On the six open SCOPe40/CATH40 tasks it wins 6/6 over MMseqs2 `-s 7.5` and takes 3 wins and 3 ties against DIAMOND `--ultra-sensitive` (better of with and without `-F 15`), with zero decoys. DIAMOND `-F 15` matches more *Sulfolobus* genes (1,413 vs. 1,378), and MMseqs2 matches more genome queries on CPU (42.5% vs. 37.8%).

| Benchmark | PARALLAX GPU (`-n 2`) | PARALLAX `--fast` (CPU) | Strongest Incumbent |
|---|---:|---:|---:|
| SCOPe40 protein (superfamily AUC1 / decoys) | **0.698** / **0** | 0.213 / 0 | Foldseek-ProstT5 (`-s 9.5`): 0.593 / 63 |
| CATH40 protein (superfamily AUC1 / decoys) | **0.658** / **3** | 0.233 / 0 | Foldseek-ProstT5 (`-s 9.5`): 0.542 / 88 |
| CATH40 full DNA `blastx` (superfamily AUC1) | **0.651** | 0.227 | DIAMOND `--ultra-sensitive -F 15`: 0.225 |
| CATH40 300-bp short reads (superfamily AUC1) | **0.568** | 0.183 | DIAMOND `--ultra-sensitive -F 15`: 0.180 |
| CATH40 5% frameshift DNA (superfamily AUC1) | **0.609** | 0.104 | DIAMOND `--ultra-sensitive -F 15`: 0.090 |
| *Sulfolobus* archaeal CDS vs. Swiss-Prot (genes) | **1,637** | 1,378 | DIAMOND `--ultra-sensitive -F 15`: 1,413 |

---

## Install & Quick Start

Precompiled wheels ship portable multi-core C++ libraries and Ada/Hopper CUDA kernels on Linux.

```bash
pip install parallax-align

# Download the prebuilt UniProtKB/Swiss-Prot index (works for both GPU and --fast CPU)
parallax download-db swissprot

# Or download the compact sequence-only index for --fast CPU mode
parallax download-db swissprot --fast
```

The base install needs only NumPy and covers `--fast` on any CPU plus default mode on Ada/Hopper GPUs; for default mode on older GPUs or CPU, use `pip install "parallax-align[torch]"`.

### Command-Line Usage

```bash
# Default structural search (GPU or CPU)
parallax makedb -i targets.faa -d targets.pxdb
parallax blastp -d targets.pxdb -q proteins.faa -o hits_protein.tsv
parallax blastx -d targets.pxdb -q reads.fastq.gz -o hits_dna.tsv.gz
parallax tblastn -q proteins.faa -s contigs.fna -o hits_tblastn.tsv
parallax tblastx -q contigs_a.fna -s contigs_b.fna -o hits_tblastx.tsv

# Fast pure-CPU search (no GPU or PyTorch required; native frameshift alignment)
parallax blastx --fast -d targets.pxdb -q reads.fastq.gz -o hits_fast.tsv --threads 16
parallax blastp --fast -d targets.pxdb -q proteins.faa -o hits_fast_bp.tsv --threads 16
```

### Python API & Single-Cell `.pbx` Input

```python
import parallax
from parallax.fast_cpu import fast_search

db = parallax.download_db("swissprot")
hits = parallax.search("reads.fna", db, out_tsv="hits.tsv")
fast_search("reads.fna", db, out_tsv="hits_fast.tsv", mode="blastx")
parallax.select_fasta_from_pbx("dataset.pbx", "proteome.faa", "markers.faa")
```

You can also pass a `.pbx` file or URL directly to the CLI with `-q dataset.pbx` or `--pbx dataset.pbx`.

---

## How It Works

In default mode, PARALLAX uses the frozen [Rostlab/ProstT5](https://huggingface.co/Rostlab/ProstT5) encoder (Heinzinger et al., *NAR Genomics and Bioinformatics* 2024; MIT License — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)) to predict per-residue 3Di structural alphabets, confidence scores, and sequence profiles, storing them in memory-mapped database blocks. Fast structural and sequence prefilters feed a frameshift-aware dynamic programming aligner that scores amino-acid evolution and structural geometry jointly, refines hits through a second pass (`-n 2` default; `-n 1` for single-pass speed), and calibrates every E-value against sequence composition and reversed-target controls. Passing `--fast` switches to a pure-C++ BLOSUM62 spaced-seed and banded frameshift aligner.

## Tradeoffs & Scope

- **Runtime & memory:** On Ada/Hopper (`sm_89`/`sm_90`) Linux GPUs, default structural mode runs natively via `libcuda` with zero PyTorch imported at runtime, using 2.1 GiB GPU VRAM (3.1 GiB total Host+VRAM) on SCOPe40/CATH40 proteins, 2.7 GiB VRAM (7.5 GiB total) for 10,000 proteins vs. 558,661 Swiss-Prot targets in 108–112 s (`-n 2`, `-e 10`, `-k 500`), and 2.8 GiB VRAM (8.2 GiB total) for 2,317 *Sulfolobus* CDS in 137 s (2.3 minutes) on one H100. Older CUDA GPUs (`sm_75`/`sm_80`/`sm_86`) and CPU default mode run through PyTorch (the optional `[torch]` extra).
- **Pretrained encoder overlap:** ProstT5 was pretrained on UniRef50 and AlphaFoldDB, the same open structural corpus used by Foldseek-ProstT5.
- **Benchmark protocol:** Half of each SCOPe40/CATH40 database is reversed decoys; ignoring them, the leads over Foldseek `-s 9.5` are +8.7 and +9.5 points. The speedups start from raw sequence: with queries already encoded, Foldseek `--gpu 1` searches both sets in 9.3 s, less than the 13.1 s PARALLAX needs for encoding and both passes.
- **Small databases:** With only about 100 targets, default mode at the loose `-e 10` reports most targets even for random queries. In random-protein tests at that size, E ≤ 0.1 gave fewer than 0.1 false hits per query and E ≤ 1e-3 gave none, so use a stricter cutoff there.
- **Platform notes:** `--fast` uses OpenMP multi-threading on Linux and runs single-threaded on macOS; DNA windows over 12 kb tile with 3 kb overlap.

## Reproduce, History, Citation & License

- Reproduce open benchmarks and controls: `python3 benchmarks/reproduce.py --mode quick --fast` (offline, ~15 s) or `python3 benchmarks/reproduce.py --mode public --data-dir ./parallax_public_data` (downloads official SCOPe40 2.08 + CATH40 S40 and benchmarks installed Foldseek/DIAMOND/MMseqs2).
- Release notes and historical tables: [CHANGELOG.md](CHANGELOG.md), [docs/BENCHMARK_HISTORY.md](docs/BENCHMARK_HISTORY.md), [docs/PREBUILT_INDEX_PLAN.md](docs/PREBUILT_INDEX_PLAN.md).
- Released under the [MIT License](LICENSE); third-party model licenses in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

```bibtex
@software{tarashansky2026parallax,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {PARALLAX: Zero-Tuning Structural-Evolutionary Sequence Alignment},
  year    = {2026},
  version = {1.5.0},
  url     = {https://github.com/openevidence/parallax},
  note    = {Corresponding author: OpenEvidence}
}
```
