# Prebuilt Reference Databases & Hosting Plan

Building a full ProstT5-24L `.pxdb` index requires running the 1.2B-parameter protein language model over every target residue (~22.7 min on a single H100 GPU for UniProtKB/Swiss-Prot's 576,073 proteins / 209.2M residues). Shipping SHA-256-verified prebuilt `.pxdb` archives removes that indexing barrier so both default structural searches and `--fast` CPU searches work immediately after `pip install parallax-align`.

## Live Prebuilt Databases (`v0.13.0`)

| Name | Source Release | License | Mode | Compressed Size | SHA-256 | Host |
|---|---|---|---|---:|---|---|
| `swissprot` | UniProtKB/Swiss-Prot 2026_04 (576,073 proteins) | CC BY 4.0 | Full ProstT5-24L (`scoring_version=11`, works with default & `--fast`) | 761.1 MB | `adbcbe841fa8f87838b58515a98fec7e9f97484971b82ef6feb3d16b9fb3deb4` | GitHub Releases (`v0.13.0`) |
| `swissprot-fast` | UniProtKB/Swiss-Prot 2026_04 (576,073 proteins) | CC BY 4.0 | Sequence-only `aa_only` (for `--fast`) | 116.9 MB | `43fa959300c4e2920ed29372916118cdada97572d047d92abfb0226f60a35bda` | GitHub Releases (`v0.13.0`) |

Both archives include `LICENSE_UNIPROT.txt` (CC BY 4.0 attribution, source URL, source SHA-256, and modification notice) and are verified byte-exact after round-trip extraction.

## Scaling Beyond GitHub Releases (Planned: Hugging Face Hub)

GitHub Releases caps single assets at 2 GiB, which fits Swiss-Prot (761 MB) and PDB (~300 MB) cleanly. Larger reference corpora — starting with **UniRef50** (~65M clusters, ~18B AA, ~65 GB compressed) — will be hosted on Hugging Face Hub (`openevidence/parallax-databases`) using the multi-part shard manifest already supported in `src/parallax/_download_db.py` (`provider: "huggingface"` with per-shard SHA-256 verification and resumable HTTP Range downloads). `parallax download-db --list` lists only databases with live, verified download URLs.
