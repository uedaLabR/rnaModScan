# Softmasked genome reference (hg38/GRCh38)

## What rnaModScan needs

Supply a genome FASTA whose repeat bases are represented by lowercase `a/c/g/t`.
The nucleotide sequence is retained. The existing reader in
[`utils/references/softmask.py`](../utils/references/softmask.py) derives the
sequence and binary repeat flags from the same window: lowercase `acgt` supplies
repeat evidence; uppercase bases, `N/n` and padding do not. Keep the case of the
original file when copying or processing it. An all-uppercase reference loses
these repeat flags, even if its nucleotide sequence and coordinates match.

An already softmasked FASTA does not need another RepeatMasker run. These neural
input features require no separate RepeatMasker annotation file. The study's
descriptive repeat-family/Alu analyses used separate annotations; a binary FASTA
mask does not specify repeat families or measure RNA secondary structure.

The genome FASTA, modification-site reference catalog (`references.catalog`) and
optional gene annotation (`references.gtf`) have different roles. The included
RMBase/experimental-site BEDs do not supply the genome sequence or its mask.

## Human reference used in the study

The study's configured genome was `/share/reference/hg38.fa`: hg38/GRCh38 with
455 contigs, including alternative and random contigs. Saved training-feature
records identify this file as 3,273,481,150 bytes and record the index hash below.
That local path is a record of the analysis environment; readers should use the
path where they prepare their own copy.

On 7 December 2026, all 455 contigs were compared with the local UCSC `hg38.2bit`
file. Its MD5 matches the checksum in the
[official UCSC initial-release manifest](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/md5sum.txt).
All 3,209,286,105 bases matched, including letter case and therefore the repeat
mask. This identifies the study genome as sequence- and mask-equivalent to the
UCSC initial hg38 reference, rather than a patch-14 or primary-chromosome-only
download. This was a reference-identity check; no prediction, training or
manuscript analysis was repeated.

| Study file | Checksum |
| --- | --- |
| `hg38.fa` | SHA-256 `5be01555d98347fdb3714dc84c6f77c9d8bc774adcf32c6f7a8fa06f5baf5e51` |
| `hg38.fa.fai` | SHA-256 `3b425de206296a5c8053023fa5ca61da43cfe78c1737c12e58c83367c7e83c21` |
| UCSC `hg38.2bit` | MD5 `dcc3ea27079aa6dc3f9deccd7275e0f8` |

FASTA line wrapping or contig ordering can change the FASTA/index file hashes
without changing the sequences and their case. Contig lengths alone do not
verify that a file has the same repeat mask.

## Download and index

Use [UCSC `hg38.fa.gz`](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz).
The root `bigZips/` file is the initial-release reference; `latest/` can point to
a different patch release. The
[UCSC README](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/README.txt)
explains that this FASTA already contains RepeatMasker and Tandem Repeats Finder
masking. **The similarly named `hg38.fa.masked.gz` uses `N` for repeats and is
not the softmasked input described here.**

With `curl`, `gzip`, `md5sum` and `samtools` available, choose a new directory:

```bash
mkdir -p reference_genomes/hg38
cd reference_genomes/hg38
curl --fail --location --retry 3 --output hg38.fa.gz \
  https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz
printf '%s  %s\n' '1c9dcaddfa41027f17cd8f7a82c7293b' 'hg38.fa.gz' | md5sum --check -
gzip --decompress --keep hg38.fa.gz
samtools faidx hg38.fa
```

The compressed-file MD5 above is from the linked UCSC manifest. The
[`samtools faidx` command](https://www.htslib.org/doc/samtools-faidx.html), without
a region argument, creates `hg38.fa.fai` next to `hg38.fa`. Index the actual file
you will use; retain the lowercase bases. These commands are preparation
instructions and were not executed against a new genome during this
documentation update.

## Configure prediction

For a host installation, edit your local YAML:

```yaml
genome: hg38
references:
  fasta: /absolute/path/to/reference_genomes/hg38/hg38.fa
  catalog: null
```

The `.fai` file must have the same basename and directory as the FASTA. Absolute
paths avoid confusion when the YAML is copied; relative paths are resolved from
the YAML's directory. Your BAM and reference must agree in assembly, contig
names, lengths and base sequences. rnaModScan does not perform liftover or
chromosome renaming. Use the assembly matching your sample, rather than changing
the FASTA solely to match the filename in an example.

For the [Docker configuration](../docker/README.md#configure-mounted-inputs),
mount the directory containing both `hg38.fa` and `hg38.fa.fai` read-only at
`/genome`, and set `references.fasta: /genome/hg38.fa` inside the container.
The repository and images include modification-site maps, but the genome FASTA
and its index are obtained separately.
