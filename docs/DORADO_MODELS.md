# Dorado model versions and reproducibility

## Models used for the manuscript

**The joint adenine modification model was `inosine_m6A_2OmeA@v1`.**
The simplex basecalling model's `@v6.0.0` is a separate version number.

The identifiers below were checked on 9 December 2026 against the raw
`bam_header_sam` strings saved in the completed feature-extraction manifests
for all four study datasets. Their program/read-group records also match the
frozen header evidence used to prepare Supplementary Methods S1. This check
used the saved headers; the original BAM paths were not accessible on the
documentation host. No basecalling, training, inference or manuscript analysis
was repeated.

| Dataset | Recorded simplex model | Recorded joint adenine model |
| --- | --- | --- |
| HEK293T cellular RNA (`HEK293T_WT`) | `rna004_sup@v6.0.0` | `inosine_m6A_2OmeA@v1` |
| HEK293T IVT | `rna004_sup@v6.0.0` | `inosine_m6A_2OmeA@v1` |
| HeLa cellular RNA (`HeLa_WT`) | `rna004_sup@v6.0.0` | `inosine_m6A_2OmeA@v1` |
| HeLa IVT | `rna004_sup@v6.0.0` | `inosine_m6A_2OmeA@v1` |

The executable version was `Dorado 2.1.2+8b8fc5d`. All four saved headers record
the following modification-model identifiers:

```text
rna004_sup@v6.0.0_m5C_2OmeC@v1
rna004_sup@v6.0.0_inosine_m6A_2OmeA@v1
rna004_sup@v6.0.0_pseU_2OmeU@v1
rna004_sup@v6.0.0_2OmeG@v1
```

These strings reproduce the header identifiers as recorded. Input directory
names, today's downloaded-model directories and local configuration suffixes
are not evidence of which model produced an existing BAM. For example, the
`v2` in `prediction/config_hela_wt_v2.yaml` identifies a local configuration
revision; that study configuration's input header records the modification
model `@v1`.

## Why automatic selection can give a different model

Oxford Nanopore documents the two model-version fields separately:
the first belongs to the simplex model, and the second to its compatible
modification model. A model complex such as
`sup@v6.0.0,inosine_m6A_2OmeA` fixes only the simplex version. When the
modification version is omitted, automatic selection can choose the latest
compatible modification model supported by that Dorado installation. The
`--modified-bases` option also selects a compatible modification model without
pinning its version.

See the official
[model-version explanation](https://software-docs.nanoporetech.com/dorado/latest/models/models/#model-version-numbers)
and [model-selection documentation](https://software-docs.nanoporetech.com/dorado/latest/models/selection/).
The fact that a current installation selects `@v2` does not establish that an
older BAM was generated with `@v2`.

## Explicitly select the study versions

With a Dorado installation that supports these exact models, the following
example makes every modification version explicit:

```bash
dorado basecaller \
  "sup@v6.0.0,m5C_2OmeC@v1,inosine_m6A_2OmeA@v1,pseU_2OmeU@v1,2OmeG@v1" \
  /absolute/path/to/pod5 \
  --models-directory /absolute/path/to/models \
  --device cuda:all --estimate-poly-a > calls.bam
```

This is a version-pinned preparation example, not a verbatim historical command
or a command executed during this documentation update. The historical command
omitted the modification suffixes; the saved output headers establish that
`@v1` was selected. Model availability depends on the installed Dorado version.
Model paths can also be selected explicitly as described in the official guide.
Use a fresh output filename when running an example.

Alignment, genome selection and modkit pileup are subsequent steps; this
basecalling example alone does not reproduce the full manuscript workflow.
Use the [softmasked reference guide](SOFTMASKED_REFERENCE.md) for the study genome.

## Check the models that actually produced your BAM

Inspect the Dorado `@PG` program records and `@RG` read-group records:

```bash
samtools view -H /absolute/path/to/calls.bam | grep -E '^@(PG|RG)'
```

In particular, inspect `basecall_model=` and `modbase_models=`. Repeat this for
each sample, and for every read group in a merged BAM. The official
[Dorado FAQ](https://software-docs.nanoporetech.com/dorado/latest/troubleshooting/faq/#which-model-did-i-use)
describes these header fields.

The supplied rnaModScan checkpoints consume Dorado calls and ML scores.
The manuscript's reported results apply to its recorded `@v1` inputs; they do
not establish equivalent performance with `inosine_m6A_2OmeA@v2`. A matching
input schema does not by itself validate predictions after a modification-model
change. This documentation update neither evaluates `@v2` nor changes the
program, model weights or reported analyses.
