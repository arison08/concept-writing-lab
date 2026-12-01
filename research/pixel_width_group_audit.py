"""Audit a new COCO val2017 image group for a later frozen pixel-to-width test. Records and file metadata only.

Reuses the audit functions of research/input72_newimage_test.py (imported, not modified; that file is hashed in a
frozen manifest). The scan skips only this audit's own output directory, so it also reads the input72_newimage records
that list the 100 frozen images.

Selection: [500:1500] in the project's shuffle order, excluding the 100 IDs in input72_newimage/frozen__v1.json, both
46-image boundary groups, every ID found in any scanned record, and any ID without a local file; the first 100 that
remain. No image is opened: availability uses the file system's metadata and the COCO annotation record only.
"""
import argparse
import json
import os
import time
from pathlib import Path

import input72_newimage_test as T

OUT = T.REPO / "research/audit/pixel_width_group"
FROZEN = T.REPO / "research/audit/input72_newimage/frozen__v1.json"
SCORE = T.REPO / "research/audit/input72_newimage/score__v1.json"
N_IMAGES = 100
SLICE = (500, 1500)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = OUT / f"audit__{args.tag}.json"
    if out.exists():
        raise SystemExit(f"{T.rel(out)} exists; use a fresh --tag")
    T.OUT = OUT                               # the scanner skips only this audit's own outputs
    coco = T.load_coco()
    ids, pos, shuffle_checks = T.slice_map(coco)
    if not (shuffle_checks["confirmation_slice_sha_matches"] and shuffle_checks["sealed_slice_sha_matches"]):
        raise SystemExit(f"slice order does not reproduce the recorded hashes: {shuffle_checks}")
    frozen = json.loads(FROZEN.read_text())
    frozen_ids = frozen["image_ids"]
    if T.ids_sha(frozen_ids) != frozen["image_ids_sha256"]:
        raise SystemExit("frozen__v1 image list does not match its recorded hash")
    split = json.loads(T.SPLIT.read_text())
    boundary = set(split["discovery_images"]) | set(split["validation_images"])
    excluded = set(frozen_ids) | boundary
    a, b = SLICE
    pool_order = ids[a:b]
    if any(not a <= pos[i] < b for i in frozen_ids):
        raise SystemExit("frozen images are not all inside the candidate slice")
    per_file, coverage = T.scan(set(ids), set(pool_order))
    hits = {}
    for f, h in per_file.items():
        for rule, found in h.items():
            for i in found:
                hits.setdefault(i, set()).add(f)
    chosen, rejected, last_pos = [], {"frozen_new_image_test": 0, "record_hit": 0, "missing_or_empty_file": 0}, None
    meta = {}
    for iid in pool_order:
        if iid in excluded:
            rejected["frozen_new_image_test"] += 1
            continue
        if iid in hits:
            rejected["record_hit"] += 1
            continue
        info = coco.imgs[iid]
        path = T.COCO_ROOT / "val2017" / info["file_name"]
        try:
            st = os.stat(path)
        except FileNotFoundError:
            st = None
        if st is None or st.st_size == 0:
            rejected["missing_or_empty_file"] += 1
            continue
        chosen.append(iid)
        meta[iid] = {"file_name": info["file_name"], "bytes": st.st_size, "width": info["width"],
                     "height": info["height"], "annotations": len(coco.getAnnIds(imgIds=iid, iscrowd=None))}
        last_pos = pos[iid]
        if len(chosen) == N_IMAGES:
            break
    if len(chosen) < N_IMAGES:
        raise SystemExit(f"only {len(chosen)} eligible images; stopping")
    frozen_hit_ids = sorted(set(frozen_ids) & set(hits))
    overlap = {"frozen_new_image_test": sorted(set(chosen) & set(frozen_ids)),
               "boundary_groups": sorted(set(chosen) & boundary)}
    dims = [(m["width"], m["height"]) for m in meta.values()]
    rec = {
        "purpose": "Proposed held-out image group for a later frozen pixel-to-width test (pixel features -> input 72 "
                   "natural-versus-shuffle type-5 width change). Proposal only: no pixel gate, no detector run.",
        "candidate_slice": list(SLICE), "slice_role": T.SLICE_ROLES[SLICE], "shuffle_checks": shuffle_checks,
        "sealed": "[4000:5000]: positions excluded by construction; IDs only hashed in memory against the ROME "
                  "manifest and never written; no image opened. All other reserved slices are outside the candidate "
                  "slice and untouched.",
        "exclusions": {"frozen_new_image_test": {"source": T.rel(FROZEN), "sha256": T.sha(FROZEN), "n": len(frozen_ids),
                                                 "image_ids_sha256": frozen["image_ids_sha256"],
                                                 "found_by_scan": len(frozen_hit_ids)},
                       "boundary_groups": {"source": T.rel(T.SPLIT), "n": len(boundary),
                                           "positions": [min(pos[i] for i in boundary), max(pos[i] for i in boundary)]},
                       "record_hits_in_slice": len(set(hits) - set(frozen_ids))},
        "scan": coverage, "files_with_slice_hits": len(per_file),
        "files_by_slice_hits": sorted(((f, len(set().union(*h.values()))) for f, h in per_file.items()),
                                      key=lambda x: -x[1])[:40],
        "selection_rule": f"first {N_IMAGES} IDs of [{a}:{b}] in shuffle order that are not in frozen__v1, not in "
                          "either boundary group, have no strict/broad/file-name hit in any scanned record, and have a "
                          "non-empty local file",
        "rejected_before_n": rejected, "last_position_used": last_pos, "overlap": overlap,
        "image_ids": chosen, "image_ids_sha256": T.ids_sha(chosen), "images_opened": 0,
        "local_files": {"root": str(T.COCO_ROOT / "val2017"), "present": len(meta),
                        "bytes_total": sum(m["bytes"] for m in meta.values()),
                        "bytes_min": min(m["bytes"] for m in meta.values()),
                        "annotation_size_range": [[min(w for w, _ in dims), min(h for _, h in dims)],
                                                  [max(w for w, _ in dims), max(h for _, h in dims)]],
                        "per_image": meta},
        "related_records": {"frozen_score": T.rel(SCORE), "frozen_score_sha256": T.sha(SCORE)},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script_sha256": T.sha(Path(__file__)), "reused_audit_code_sha256": T.sha(T.SCRIPT),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    (OUT / f"manifest__{args.tag}.json").write_text(json.dumps({
        "status": "proposed; not frozen; no pixels or detector outputs measured",
        "dataset": "COCO val2017", "order": "sorted image IDs, random.Random(0).shuffle",
        "slice": list(SLICE), "image_ids": chosen, "image_ids_sha256": rec["image_ids_sha256"],
        "excludes": {"input72_newimage_frozen__v1": frozen["image_ids_sha256"], "boundary_groups": len(boundary)},
        "audit": T.rel(out), "cells_suggested": frozen["cells"]}, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("shuffle_checks", "exclusions", "files_with_slice_hits", "rejected_before_n",
                                          "last_position_used", "overlap", "image_ids_sha256")}, indent=1))
    print(T.rel(out))


if __name__ == "__main__":
    main()
