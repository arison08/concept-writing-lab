# Image group audit for a frozen pixel-to-width test (v1)

**Status: proposed, not frozen.** No image has been opened, pixel-gated or run through the detector. Proposed ID manifest: [`manifest__v1.json`](manifest__v1.json) (100 IDs, list SHA-256 `1ac64791f115c1fb…`). Full record: [`audit__v1.json`](audit__v1.json). Script: [`research/pixel_width_group_audit.py`](../../pixel_width_group_audit.py).

## Group

The group is the first 100 eligible IDs of COCO val2017 `[500:1500]`, in the project's order: sorted IDs, `random.Random(0).shuffle`. The selection stopped at shuffle position 705. An ID was eligible if it was:

- not among the 100 images in [`input72_newimage/frozen__v1.json`](../input72_newimage/frozen__v1.json), which were checked against that file's recorded list hash;
- not in either 46-image boundary group (positions 2901–2999, outside this slice);
- not mentioned in any scanned record;
- backed by a non-empty local file.

The overlap of the chosen group with the frozen 100 and with the boundary groups is none in both cases. Selection skipped 100 frozen IDs and 6 IDs with record hits before reaching 100.

## Prior use

- **Slice role:** the original held-out detector test. Earlier runs passed every image through the detector for baseline AP, for AP of the channel-146 ×1.5 edit, and for the CPU AP rerun. They saved aggregate AP only.
- **This study:** no surround stimulus, SE clamp, activation patch, width readout or pixel gate has touched these 100 images, according to the record scan.
- **Neighbouring images:** the frozen input-72 new-image test used 100 other images of the same slice, and that test has been scored.
- **Checkpoint:** COCO val2017 was not used to train the checkpoint, but it is the checkpoint's standard evaluation set. Dissection and fine-tuning used train2017, whose IDs are disjoint.

## Reserved slices

- **`[4000:5000]` stays sealed.** Its positions are excluded by construction. Its IDs were hashed in memory only to confirm the slice order against the ROME manifest, which matched for both the confirmation and sealed slices. They were never written, and none was opened.
- **Other reserved or used slices** (`[0:500]` and `[1500:4000]`) lie outside the candidate slice and were not read.

## Record scan

The scan used the frozen runner's audit code, imported unchanged. It covered 1,591 text-like files, including gzip, HTML, SVG and extensionless files, under:

- `research`, `detector`, `comparison`, `tracking`, `harness`, `notes`, `skills` and `breakout_replication`;
- `~/Projects/weight-space-programming`.

It applied three rules: the earlier freshness rule, a broad standalone-integer rule, and file names. Unlike the previous audit, it also read the `input72_newimage` records, and it found all 100 frozen IDs there, which confirms the explicit exclusion. Within the slice, 33 other IDs appear in records, the same count as the previous audit, and all were rejected.

## Local availability (file metadata only)

- All 100 files are present under `~/data/coco/val2017`, at least 10.5 kB each and 15.8 MB in total.
- Annotation sizes range from 256×200 to 640×640.
- Each has between 1 and 25 annotations. Content was not used for selection.

## Why the group suits a pixel-to-width test

1. **Same population and exposure as the scored new-image group.** It comes from the same slice, through the same shuffle and the same aggregate-AP-only history. A pixel-to-width model developed on that group's measured widths (with or without the 46 boundary validation images) can then be evaluated here without a population shift.
2. **No width or pixel-gate measurement exists for these images.** A forecast scored here would be its first contact with them.
3. **Enough images.** With 8 cells each and the 90.4% acceptance seen on the sibling group, about 720 cells are expected, well above the earlier 40-image and 250-cell bars.

## Limits

- **Not covered:**
  - binary arrays (npz, pt, raster images, PDFs, EPUB);
  - runs that never saved per-image records, in particular the AP evaluations;
  - other machines;
  - how torchvision chose the checkpoint.
- **Same slice, so a weaker independence claim.** Because the group shares a slice with the development images, a passed test would show transfer to new images of the same population, not to a different image source.
- **The pixel gate counts as measurement.** Running the shared-headroom gate reads pixels, so it belongs after the pixel-to-width model and its predictions are frozen.

## Still pending

- the pixel gate, any pixel features, and detector measurement on these images;
- freezing the pixel-to-width model and the image list.
