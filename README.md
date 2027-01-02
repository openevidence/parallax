# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

&nbsp; Python 3.10+ · [Release v2.2.0](https://github.com/openevidence/parallax/releases/tag/v2.2.0) · [Changelog](CHANGELOG.md)

**PARALLAX** finds remote evolutionary and structural homologs directly from protein or raw DNA sequences—including short reads and frameshifted long reads—with zero dataset-specific tuning. One default covers `blastp`, `blastx`, `tblastn`, and `tblastx` with standard BLAST tabular (`--outfmt 6`) and `--outfmt a3m` output, alongside a pure-CPU `--fast` mode that needs no GPU or neural runtime. Given PDB or mmCIF files, it also searches and aligns protein structures on the CPU.

---

## Performance at a Glance

![PARALLAX Benchmark Comparison](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig_parallax_benchmarks.png)

- **Ahead of Foldseek across every mode:** On matched H100 benchmarks against Foldseek-ProstT5 at default `-s 9.5`, PARALLAX (`-n 2` default) leads by +10.5 points on SCOPe40 and +11.6 points on CATH40 with 50× fewer reversed protein decoys (3 vs. 151 at E ≤ 1e-3; 0 vs. 23 at E ≤ 1e-5), 2.3× faster cold end-to-end search from raw FASTA (6.5 s vs. 15.0 s), and 6× faster target database indexing (32–62 s vs. 196–391 s). Single-pass PARALLAX (`-n 1`: 0.680 / 0.638 in 4.0 s) still leads Foldseek `-s 9.5`, `--gpu 1` (0.589 / 0.536), ModernProst (0.593 / 0.535), and 2-pass Foldseek (0.575 / 0.534, where decoys rise to 243 and 292).
- **Translated DNA and frameshifts:** On CATH40 5%-frameshifted DNA, PARALLAX leads `DIAMOND --ultra-sensitive -F 15` by 6.8× (0.609 vs. 0.090; 60× over default DIAMOND) and leads all sequence aligners on full-length DNA, 300-bp reads, and 150-bp reads.
- **Strict low-identity generalization:** Across six family-disjoint benchmarks restricted to at most 30% sequence identity, PARALLAX averages 0.545 superfamily AUC1 (0.709 top-hit F1) with two decoy hits across six thousand queries.
- **Real genome annotation:** Searching 2,317 archaeal *Sulfolobus* coding sequences against 558,661 Swiss-Prot proteins finds 1,637 annotated genes at strict significance (+224 over DIAMOND ultra-sensitive frameshift mode) in 2.3 minutes on one H100.
- **Pure-CPU option (`--fast`):** Runs in portable C++ with zero GPU or PyTorch import. On the six open SCOPe40/CATH40 tasks it wins 6/6 over MMseqs2 `-s 7.5` and takes 3 wins and 3 ties against DIAMOND `--ultra-sensitive` (better of with and without `-F 15`), with zero decoys. DIAMOND `-F 15` matches more *Sulfolobus* genes (1,413 vs. 1,378), and MMseqs2 matches more genome queries on CPU (42.5% vs. 37.8%); on human chromosome 21 (46.7 Mb), `tblastn --fast` searches 8 proteins in 2.5 s and 1.1 GiB.

| Benchmark | PARALLAX GPU (`-n 2`) | PARALLAX `--fast` (CPU) | Strongest Incumbent |
|---|---:|---:|---:|
| SCOPe40 protein (superfamily AUC1 / decoys) | **0.698** / **0** | 0.213 / 0 | Foldseek-ProstT5 (`-s 9.5`): 0.593 / 63 |
| CATH40 protein (superfamily AUC1 / decoys) | **0.658** / **3** | 0.233 / 0 | Foldseek-ProstT5 (`-s 9.5`): 0.542 / 88 |
| CATH40 full DNA `blastx` (superfamily AUC1) | **0.651** | 0.227 | DIAMOND `--ultra-sensitive -F 15`: 0.225 |
| CATH40 300-bp short reads (superfamily AUC1) | **0.568** | 0.183 | DIAMOND `--ultra-sensitive -F 15`: 0.180 |
| CATH40 5% frameshift DNA (superfamily AUC1) | **0.609** | 0.104 | DIAMOND `--ultra-sensitive -F 15`: 0.090 |
| *Sulfolobus* archaeal CDS vs. Swiss-Prot (genes) | **1,637** | 1,378 | DIAMOND `--ultra-sensitive -F 15`: 1,413 |

---

## Protein Structure Search

`parallax search` compares protein structures directly. It runs on ordinary CPUs, needs only NumPy, and keeps the database on disk.

![PARALLAX structure search compared with via-align and Foldseek](https://raw.githubusercontent.com/openevidence/parallax/main/figures/fig_parallax_3d_benchmarks.png)

AUC1 is the share of a query's relatives ranked above its first wrong fold. "Full list" means loose limits such as `-e 1000 -k 5000`; the default is `-e 10 -k 500`.

- **Against via-align:** with full hit lists, PARALLAX is slightly ahead on SCOPe40 (0.832 against 0.824) and among 100,000 structures (0.840 against 0.835), and finds more distant relatives on the ECOD set at half a percent false positives (72% against 64%). via-align is slightly ahead on CATH40 (0.721 against 0.713), and ahead on ECOD AUC1, at 0.1% false positives, and at default cutoffs.
- **Against Foldseek:** PARALLAX finds clearly more relatives on all four sets. Foldseek is slightly faster at 78 queries per second and builds its database in 6 seconds.
- **Memory and speed:** at the default cutoff, searching 100,000 structures with 16 threads runs about 70 queries per second in 1.0 GiB of memory; full lists run about 57 per second in 1.0 GiB, and building the database takes 3.5 minutes in 1.2 GiB. via-align builds in 4.5 minutes and runs about 44 queries per second with 30 GiB (up to 500 hits each), or about 20 per second in 9 GiB with 4 threads.
- **False matches:** none of 1,400 reversed, mirrored, scrambled or artificial structures reached E ≤ 0.1 on SCOPe40, the ECOD set, or 100,000 full-backbone structures (one did when targets held only C-alpha atoms).
- **Stability:** repeated searches give identical results. Refitting the built-in constants on another random sample changes the superfamily of the top hit for about 7% of ECOD queries and 2% of SCOPe40 queries, almost always where that hit was weak; among hits with E ≤ 0.01 it changes for at most 0.37%.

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

### Structure Search

```bash
parallax makedb -i structures/ -d structures.pxdb          # folder, archive or single PDB/mmCIF files
parallax search query.cif structures.pxdb -o hits.tsv
parallax search query.cif:A structures/ --outfmt "6 qseqid sseqid evalue tmscore lddt rmsd" -e 1000
```

### Python API & Single-Cell `.pbx` Input

```python
import parallax
from parallax.fast_cpu import fast_search

db = parallax.download_db("swissprot")
hits = parallax.search("reads.fna", db, out_tsv="hits.tsv")
fast_search("reads.fna", db, out_tsv="hits_fast.tsv", mode="blastx")
hits = parallax.search_structures("query.cif", "structures.pxdb")
parallax.select_fasta_from_pbx("dataset.pbx", "proteome.faa", "markers.faa")
```

You can also pass a `.pbx` file or URL directly to the CLI with `-q dataset.pbx` or `--pbx dataset.pbx`.

---

## How It Works

In default mode, PARALLAX uses the frozen [Rostlab/ProstT5](https://huggingface.co/Rostlab/ProstT5) encoder (Heinzinger et al., *NAR Genomics and Bioinformatics* 2024; MIT License — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)) to predict per-residue 3Di structural alphabets, confidence scores, and sequence profiles, storing them in memory-mapped database blocks. Fast structural and sequence prefilters feed a frameshift-aware dynamic programming aligner that scores amino-acid evolution and structural geometry jointly, refines hits through a second pass (`-n 2` default; `-n 1` for single-pass speed), and calibrates every E-value against sequence composition and reversed-target controls. Passing `--fast` switches to a pure-C++ BLOSUM62 spaced-seed and banded frameshift aligner.

Structure search summarizes each chain as short geometric descriptors, scans them against the whole database, and aligns the best candidates in three dimensions. Each score combines superposition, contact agreement and sequence, and is standardized against reversed structures. Relatives that are already known then support or weaken each match, counted only over the stretch of chain they share, so one domain does not hide another.

## Tradeoffs & Scope

- **Runtime & memory:** On Ada/Hopper (`sm_89`/`sm_90`) Linux GPUs, default structural mode runs natively via `libcuda` with zero PyTorch imported at runtime, using 2.1 GiB GPU VRAM (3.1 GiB total Host+VRAM) on SCOPe40/CATH40 proteins, 2.7 GiB VRAM (7.5 GiB total) for 10,000 proteins vs. 558,661 Swiss-Prot targets in 108–112 s (`-n 2`, `-e 10`, `-k 500`), and 2.8 GiB VRAM (8.2 GiB total) for 2,317 *Sulfolobus* CDS in 137 s (2.3 minutes) on one H100. Older CUDA GPUs (`sm_75`/`sm_80`/`sm_86`) and CPU default mode run through PyTorch (the optional `[torch]` extra).
- **Pretrained encoder overlap:** ProstT5 was pretrained on UniRef50 and AlphaFoldDB, the same open structural corpus used by Foldseek-ProstT5.
- **Benchmark protocol:** Half of each SCOPe40/CATH40 database is reversed decoys; ignoring them, the leads over Foldseek `-s 9.5` are +8.7 and +9.5 points. The speedups start from raw sequence: with queries already encoded, Foldseek `--gpu 1` searches both sets in 9.3 s, less than the 13.1 s PARALLAX needs for encoding and both passes.
- **Structure search:** Its constants were fitted without labels on SCOPe40 structures, and its design was chosen while watching accuracy on SCOPe40 and the ECOD set; CATH40 was scored once, afterwards. The default cutoff hides many true relatives in large databases. On real SCOPe40 queries, 37% list another fold at the loose default cutoff (E ≤ 10). Files that hold only C-alpha atoms can be searched but not checked for reversed or mirrored chains, and fewer of their relatives pass the default cutoff. Structure databases (`.pxdb`) built by 2.1.x must be rebuilt with `parallax makedb`.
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
  version = {2.2.0},
  url     = {https://github.com/openevidence/parallax},
  note    = {Corresponding author: OpenEvidence}
}
```
