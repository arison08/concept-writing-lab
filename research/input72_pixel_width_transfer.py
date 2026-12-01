"""Transfer pixel-only width predictors to the already-scored 100-image cohort."""

import argparse
import json

import numpy as np

import input72_pixel_width as model
from natural_surround_controls import pixel_env
from natural_surround_width_channels import pixels
from spatial_trace_runner import store

SOURCE = store.REPO / "research/audit/input72_newimage"
DEVELOPMENT = model.OUT / "development_v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    dev_manifest, dev_payloads, _ = store.read_run(DEVELOPMENT)
    gate_manifest, gates, _ = store.read_run(SOURCE / "gate__v1")
    measure_manifest, measurements, _ = store.read_run(SOURCE / "measure__v1")
    ids = gate_manifest["image_ids"]
    if (len(ids) != len(set(ids)) or len(ids) != 100 or len(gates) != len(ids)
            or len(measurements) != len(ids) or measure_manifest["image_ids"] != ids
            or set(ids) & set(dev_manifest["image_ids"])):
        raise SystemExit("Expected complete disjoint width development and transfer cohorts")
    saved = json.loads((SOURCE / "score__v1.json").read_text())
    if store.shard_hashes(SOURCE / "measure__v1") != saved["measure_shards_sha256"]:
        raise SystemExit("Scored width shards changed")
    gate_result = json.loads((SOURCE / "gate__v1" / "result.json").read_text())
    if (not gate_result["summary"]["passed"]
            or gate_result["shards_sha256"] != store.shard_hashes(SOURCE / "gate__v1")
            or gate_result["frozen_sha256"] != saved["frozen_sha256"]):
        raise SystemExit("Saved pixel gate failed or differs from the width run")
    dev = [r for p in dev_payloads for r in p["units"]]
    assert len(dev) == 333 and len(dev_payloads) == 46
    x, y, g = (np.array([r[k] for r in dev]) for k in ("pixels", "width", "image_id"))
    # Alphas follow the boundary-only development and regularization follow-up.
    learners = {"original_ridge": (slice(None), 100.0),
                "strong_ridge": (slice(None), 10000.0),
                "spectral_ridge": (slice(1152, None), 10000.0)}
    trained = {k: (cols, model.fit(x[:, cols], y, g, alpha)) for k, (cols, alpha) in learners.items()}
    baseline = model.median(y, g)
    env = pixel_env()
    root = model.OUT / f"transfer__{args.tag}"
    run = store.RunStore(root)
    run.open(dict(image_ids=ids, purpose="development transfer on already-scored sibling cohort",
                  model_sha256=store.sha256(model.__file__), script_sha256=store.sha256(__file__),
                  development_shards=store.shard_hashes(DEVELOPMENT),
                  gate_shards=store.shard_hashes(SOURCE / "gate__v1"),
                  width_shards=saved["measure_shards_sha256"],
                  ridge_alpha={name: alpha for name, (_, alpha) in learners.items()},
                  constant=baseline.tolist(), detector_forwards=0))
    try:
        for index, (iid, gate, measurement) in enumerate(zip(ids, gates, measurements, strict=True), 1):
            if run.done(iid):
                continue
            assert iid == gate["image_id"] == measurement["image_id"]
            accepted = {tuple(r["cell"]): r for r in gate["rows"] if r["accepted"] is not None}
            widths = {tuple(r["cell"]): r["width"] for r in measurement["units"]}
            assert set(accepted) == set(widths) and len(widths) == len(measurement["units"])
            raw = env["load"](iid)
            rows = []
            for cell, record in accepted.items():
                batches = pixels(env["grid"], raw, cell, record, env["b89"]["protocol"]["seed"])
                features = model.pixel_features(batches, cell)
                pred = {k: model.predict(m, features[None, cols])[0].tolist()
                        for k, (cols, m) in trained.items()}
                rows.append(dict(image_id=iid, cell=cell, features=features.tolist(),
                                 width=[widths[cell][k] for k in ("shuf", "nat")], predicted=pred))
            run.write(iid, dict(image_id=iid, units=rows), {})
            print(f"[{index}/{len(ids)}] image {iid}, {len(rows)} pixel replays", flush=True)
        _, payloads, _ = store.read_run(root)
        rows = [r for p in payloads for r in p["units"]]
        assert len(payloads) == len(ids) and len(rows) == saved["cells"] == 723
        widths, image_ids = (np.array([r[k] for r in rows]) for k in ("width", "image_id"))
        preds = {k: np.array([r["predicted"][k] for r in rows]) for k in trained}
        preds.update(zero=np.zeros_like(widths), constant=np.broadcast_to(baseline, widths.shape))
        results = model.report_scores(widths, preds, image_ids)
        if not (root / "score.json").exists():
            store.write_json(root / "score.json", dict(images=len(ids), cells=len(rows),
                                                      detector_forwards=0, scores=results))
        print(json.dumps(results, indent=1))
    finally:
        run.close()


if __name__ == "__main__":
    main()
