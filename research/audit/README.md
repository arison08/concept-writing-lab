# Detector evidence archive

This directory preserves run records for the detector studies. Start with the human-readable reports, then follow the run IDs in the [reproducibility notes](../../notes/REPRODUCIBILITY.md) to inspect the underlying data.

| Research question | Evidence |
|---|---|
| How do two upstream inputs combine before a bounded activation? | [Channel 229 evaluation](channel229_hinge_v1_summary.md) |
| How does a feature intervention change the FCOS response? | [FCOS feature-direction test](fcos_fpn_direction/test__primary_v2/report.md) |
| Does changing anchor height explain the response? | [Anchor-height donor test](anchor_height_donor_summary.md) |

The [Discovery Engine study](../../showcase/discovery-engine/README.md) has a separate, compact data release. Its synthetic results do not depend on downloading this archive.

## Choosing a checkout

The full Git tree includes historical per-example scores, arrays and visual diagnostics. Lightweight source archives created with `git archive` omit the bulky machine-readable outputs and images here. Use a Git checkout for replay. Some commands also require local datasets and model checkpoints.

To read the engine study in isolation, run these commands in a directory outside an existing clone.

```sh
git clone --depth 1 --filter=blob:none --sparse git@github.com:arison08/concept-writing-lab.git concept-writing-lab
cd concept-writing-lab
git sparse-checkout set showcase/discovery-engine
```

To expand that checkout with all tracked detector evidence, run `git sparse-checkout disable`. This downloads the remaining tracked files for the checked-out revision.

## What belongs in future commits

Keep source, tests, protocols, decision records and small reviewed tables in Git. Put a shareable study under `showcase/` with a description of the split, denominators, metrics, limitations and links to the evidence. Include the run tag and code revision when available.

New output directories here are ignored by default. Review specific records before publishing them. Keep raw data, checkpoint bundles, private paths, access credentials, sealed tests, recovery files and generated search populations local. Existing tracked records still show changes in Git. Review the staged diff and file list before committing.
