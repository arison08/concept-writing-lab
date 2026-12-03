"""Paired FCOS fine-tuning: default resize versus a recorded scale-augmentation schedule.

Both arms start from the same pretrained FCOS_ResNet50_FPN COCO_V1 weights and use the same train2017 examples in the
same order, the same optimizer, trainable layers, update count and seeds. The only difference is the training resize:
`default` trains at the 800/1333 px target; `scale_aug` multiplies that target per update by a factor drawn from a
recorded schedule. Both checkpoints, and the untouched pretrained model, are evaluated on original val2017 images at
the default inference resize with the person matcher, cohort and miss definitions of fcos_aug_pilot.

Data rules:
  - Optimization reads only ~/data/coco/train_subset (train2017, prepared by comparison/prepare_train_subset.py).
    The runner checks that no training image ID is a val2017 ID and that every file lives in train_subset.
  - Development evaluation uses eligible tuning images of [0:500]. No other val2017 slice is read. A confirmation
    cohort must be registered separately before any held-out evaluation.

Stages:
  smoke     tiny CPU check: both arms train a few updates, save, reload exactly and evaluate on two tuning images
  train     train both arms (resumes by arm)
  evaluate  development evaluation of pretrained, default and scale_aug on tuning images

Checkpoints hold only the trainable parameters (*.pt files are git-ignored); manifests record their SHA-256.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models.detection import fcos_resnet50_fpn

import fcos_aug_pilot as pilot

SCRIPT = Path(__file__).resolve()
OUT = pilot.REPO / "research/audit/fcos_train_aug"
TRAIN_ROOT = pilot.COCO_ROOT / "train_subset"
TRAIN_ANN = pilot.COCO_ROOT / "annotations/train_subset.json"
ARMS = ("default", "scale_aug")
DEFAULT_SCALES = [0.8, 0.9, 1.0, 1.1, 1.2]


# ------------------------------------------------------------------------------------------------ data
def train_items(val_ids):
    data = json.loads(TRAIN_ANN.read_text())
    boxes = {}
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        if a.get("iscrowd") or w <= 1 or h <= 1:
            continue
        boxes.setdefault(a["image_id"], []).append(([x, y, x + w, y + h], a["category_id"]))
    items = {im["id"]: (TRAIN_ROOT / im["file_name"], boxes[im["id"]]) for im in data["images"] if im["id"] in boxes}
    leak = set(items) & set(val_ids)
    if leak:
        raise SystemExit(f"Training IDs overlap val2017: {sorted(leak)[:5]}")
    outside = [str(p) for p, _ in items.values() if p.parent != TRAIN_ROOT or not p.exists()]
    if outside:
        raise SystemExit(f"Training files missing or outside train_subset: {outside[:3]}")
    return items


def example_order(ids, n_examples, seed):
    """Concatenated per-epoch shuffles of the sorted training IDs, seeded by (seed, epoch)."""
    base, order, epoch = sorted(ids), [], 0
    while len(order) < n_examples:
        e = list(base)
        random.Random(f"{seed}:{epoch}").shuffle(e)
        order += e
        epoch += 1
    return order[:n_examples], epoch


def scale_schedule(arm, updates, scales, seed):
    if arm == "default":
        return [1.0] * updates
    rng = random.Random(f"{seed}:scale")
    return [rng.choice(scales) for _ in range(updates)]


def load_train_image(path, device):
    return TF.pil_to_tensor(Image.open(path).convert("RGB")).float().div(255.0).to(device)


def ids_digest(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ model
def build_model(device, trainable):
    model = fcos_resnet50_fpn(weights=pilot.WEIGHTS, score_thresh=0.05).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    groups = {"head": model.head, "fpn": model.backbone.fpn}
    for name in trainable:
        for p in groups[name].parameters():
            p.requires_grad_(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return model


def trainable_state(model):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in names}


def tensor_digest(state):
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].contiguous().numpy().tobytes())
    return h.hexdigest()


def load_checkpoint(path, device, trainable):
    model = build_model(device, trainable)
    state = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    expected_missing = set(model.state_dict()) - set(state)
    if unexpected or set(missing) != expected_missing:
        raise SystemExit(f"Checkpoint keys do not match: unexpected {unexpected[:3]}")
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


def set_train_resize(model, scale):
    model.transform.min_size, model.transform.max_size = (pilot.BASE_MIN * scale,), pilot.BASE_MAX * scale


# ------------------------------------------------------------------------------------------------ training
def train_arm(run, arm, manifest, items, device):
    arm_dir = run / "arms" / arm
    ckpt = arm_dir / "checkpoint.pt"
    if (arm_dir / "train_summary.json").exists():
        print(f"{arm}: already trained, skipping")
        return json.loads((arm_dir / "train_summary.json").read_text())
    arm_dir.mkdir(parents=True, exist_ok=True)
    cfg = manifest["training"]
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model = build_model(device, cfg["trainable"])
    init_digest = tensor_digest(trainable_state(model))
    if init_digest != manifest["initial_trainable_digest"]:
        raise SystemExit(f"{arm}: initial weights differ from the manifest")
    model.train()
    model.backbone.body.eval()                        # frozen body: FrozenBatchNorm, kept in eval mode
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=cfg["lr"], momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
    order, schedule = manifest["example_order"], manifest["scale_schedule"][arm]
    b, accum = cfg["batch"], cfg["accum"]
    log = open(arm_dir / "train_log.jsonl", "w")
    t0 = time.time()
    for u in range(cfg["updates"]):
        lr = cfg["lr"] * min(1.0, (u + 1) / max(1, cfg["warmup"]))
        for g in opt.param_groups:
            g["lr"] = lr
        set_train_resize(model, schedule[u])
        opt.zero_grad(set_to_none=True)
        losses_sum = {}
        for k in range(accum):
            ids = order[(u * accum + k) * b:(u * accum + k + 1) * b]
            images = [load_train_image(items[i][0], device) for i in ids]
            targets = [{"boxes": torch.tensor([bx for bx, _ in items[i][1]], dtype=torch.float32, device=device),
                        "labels": torch.tensor([c for _, c in items[i][1]], dtype=torch.int64, device=device)}
                       for i in ids]
            losses = model(images, targets)
            loss = sum(losses.values()) / accum
            loss.backward()
            for name, v in losses.items():
                losses_sum[name] = losses_sum.get(name, 0.0) + float(v) / accum
        if not all(np.isfinite(v) for v in losses_sum.values()):
            raise SystemExit(f"{arm}: non-finite loss at update {u}: {losses_sum}")
        opt.step()
        log.write(json.dumps({"update": u, "scale": schedule[u], "lr": lr, **losses_sum}) + "\n")
        if (u + 1) % cfg["log_every"] == 0 or u + 1 == cfg["updates"]:
            log.flush()
            print(f"{arm} update {u + 1}/{cfg['updates']} scale {schedule[u]} loss "
                  f"{sum(losses_sum.values()):.4f} {(time.time() - t0) / (u + 1):.2f} s/update", flush=True)
    log.close()
    set_train_resize(model, 1.0)
    state = trainable_state(model)
    tmp = ckpt.with_name("checkpoint.pt.partial")
    torch.save(state, tmp)
    tmp.replace(ckpt)
    model.eval()
    reload_check = check_reload(model, ckpt, device, cfg["trainable"], manifest["reload_check_image"])
    if not reload_check["pass"]:
        raise SystemExit(f"{arm}: reload check failed {reload_check}")
    summary = {"arm": arm, "checkpoint": pilot.rel(ckpt), "checkpoint_sha256": pilot.sha(ckpt),
               "final_trainable_digest": tensor_digest(state), "initial_trainable_digest": init_digest,
               "updates": cfg["updates"], "examples_seen": cfg["updates"] * accum * b,
               "scale_counts": {str(s): schedule.count(s) for s in sorted(set(schedule))},
               "train_log_sha256": pilot.sha(arm_dir / "train_log.jsonl"), "seconds": time.time() - t0,
               "reload_check": reload_check, "finished": pilot.now()}
    pilot.write_new(arm_dir / "train_summary.json", summary)
    return summary


@torch.no_grad()
def check_reload(model, ckpt, device, trainable, iid):
    """The reloaded checkpoint must reproduce the in-memory model's default-resize detections exactly."""
    coco, _, _, _ = pilot.coco_and_order()
    img, _ = pilot.load_image(coco, iid, device)
    a, _, _ = pilot.run_arm(model, img, "baseline")
    b, _, _ = pilot.run_arm(load_checkpoint(ckpt, device, trainable), img, "baseline")
    d = pilot.det_diff(a, b)
    return {"image_id": iid, **d, "pass": pilot.diff_ok(d, 0.0)}


def make_manifest(args, stage, device, val_ids, items):
    n_examples = args.updates * args.accum * args.batch
    order, epochs = example_order(list(items), n_examples, args.seed)
    model = build_model(torch.device("cpu"), args.trainable)
    coco, ids, pos, _ = pilot.coco_and_order()
    check_iid = pilot.tuning_ids(coco, ids, pos, None, 1)[0]
    return {
        "stage": stage, "tag": args.tag, "created": pilot.now(), "script": pilot.rel(SCRIPT),
        "script_sha256": pilot.sha(SCRIPT), "matcher_sha256": pilot.sha(Path(pilot.__file__)),
        "command": " ".join(sys.argv), "device": str(device), "torch": torch.__version__,
        "torchvision": pilot.torchvision.__version__, "weights": str(pilot.WEIGHTS),
        "weights_sha256": pilot.sha(pilot.CHECKPOINT),
        "training": {"updates": args.updates, "batch": args.batch, "accum": args.accum, "lr": args.lr,
                     "momentum": 0.9, "weight_decay": args.weight_decay, "warmup": args.warmup,
                     "trainable": args.trainable, "seed": args.seed, "log_every": args.log_every,
                     "frozen": "backbone body (FrozenBatchNorm, eval mode); everything not in trainable",
                     "flip": False, "default_resize": [pilot.BASE_MIN, pilot.BASE_MAX]},
        "data": {"annotations": str(TRAIN_ANN), "annotations_sha256": pilot.sha(TRAIN_ANN),
                 "eligible_train_images": len(items), "epochs_started": epochs,
                 "rule": "train2017 subset only; crowd and boxes <= 1 px dropped; images with no box skipped; "
                         "val2017 overlap checked", "val2017_ids_checked": len(val_ids)},
        "scales": args.scales, "scale_schedule": {arm: scale_schedule(arm, args.updates, args.scales, args.seed)
                                                  for arm in ARMS},
        "example_order": order, "example_order_sha256": ids_digest(order),
        "initial_trainable_digest": tensor_digest(trainable_state(model)), "reload_check_image": check_iid,
        "paired": "both arms share example_order, optimizer, trainable layers, updates, seed and initial weights; "
                  "only scale_schedule differs",
    }


def open_run(run, manifest):
    path = run / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        keys = ("training", "scales", "scale_schedule", "example_order_sha256", "initial_trainable_digest",
                "script_sha256", "weights_sha256", "device")
        if any(old[k] != manifest[k] for k in keys):
            raise SystemExit(f"{pilot.rel(path)} differs from this invocation; use a fresh --tag")
        print(f"Resuming {pilot.rel(run)}")
        return old
    run.mkdir(parents=True, exist_ok=True)
    pilot.write_new(path, manifest)
    return manifest


# ------------------------------------------------------------------------------------------------ evaluation
def evaluate(run, eval_tag, ids, device, coco):
    man = json.loads((run / "manifest.json").read_text())
    out = run / f"eval__{eval_tag}"
    if (out / "summary.json").exists():
        raise SystemExit(f"{pilot.rel(out)} is complete; use a fresh eval tag")
    models = {"pretrained": None}
    for arm in ARMS:
        s = json.loads((run / "arms" / arm / "train_summary.json").read_text())
        ck = pilot.REPO / s["checkpoint"]
        if pilot.sha(ck) != s["checkpoint_sha256"]:
            raise SystemExit(f"{arm}: checkpoint changed since training")
        models[arm] = ck
    out.mkdir(parents=True, exist_ok=True)
    emanifest = {"run": pilot.rel(run), "image_ids": ids, "slice": list(pilot.TUNING),
                 "inference": "default resize 800/1333, original images, score floor 0.05",
                 "checkpoints": {a: pilot.sha(p) for a, p in models.items() if p},
                 "script_sha256": pilot.sha(SCRIPT), "created": pilot.now()}
    if not (out / "manifest.json").exists():
        pilot.write_new(out / "manifest.json", emanifest)
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    per_model = {}
    for name, ck in models.items():
        model = (pilot.load_model(device, 0.05) if ck is None
                 else load_checkpoint(ck, device, man["training"]["trainable"]))
        for k, iid in enumerate(ids):
            path = shards / f"{name}__image_{iid}.json.gz"
            if not path.exists():
                img, sha = pilot.load_image(coco, iid, device)
                anns = pilot.person_anns(coco, iid)
                dets, pre, meta = pilot.run_arm(model, img, "baseline")
                pilot.write_gz(path, {"image_id": iid, "file_sha256": sha, "annotations": anns,
                                      "arm": pilot.arm_record(dets, pre, meta, anns)})
            per_model.setdefault(iid, {})[name] = pilot.read_gz(path)
        del model
        print(f"evaluated {name} on {len(ids)} images", flush=True)
    records = [{"image_id": iid, "annotations": per_model[iid]["pretrained"]["annotations"],
                "arms": {n: per_model[iid][n]["arm"] for n in models}} for iid in ids]
    comparisons, rows_all = [], []
    for ref, arm in (("default", "scale_aug"), ("pretrained", "default"), ("pretrained", "scale_aug")):
        view = [{**r, "arms": {"baseline": r["arms"][ref], arm: r["arms"][arm]}} for r in records]
        res, rows = pilot.score_arm(view, arm, 0.30, 0.50, 2000, 0.95, 0)
        res["reference"] = ref
        comparisons.append(res)
        rows_all += [{**row, "reference": ref} for row in rows]
    census = {n: pilot.miss_census([{**r, "arms": {"baseline": r["arms"][n]}} for r in records], 0.05)[0]
              for n in models}
    pilot.write_rows(out / "cohort_rows.csv", rows_all)
    summary = {"label": "development evaluation on tuning images", "n_images": len(ids), "comparisons": comparisons,
               "miss_census": census, "threshold": 0.50, "band": [0.30, 0.50]}
    pilot.write_new(out / "summary.json", summary)
    lines = [f"# FCOS training-augmentation development evaluation ({pilot.rel(out)})", "",
             f"{len(ids)} tuning images, original images at the default resize. Rows compare the arm against the "
             f"reference named in the arm column; the cohort is the reference model's [0.30, 0.50) matches.", ""]
    for c in comparisons:
        c["arm"] = f"{c['arm']} vs {c['reference']}"
    lines += pilot.table(comparisons) + ["", f"Miss census by model: {census}", ""]
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return summary


# ------------------------------------------------------------------------------------------------ commands
def setup(args, stage):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    coco, ids, pos, _ = pilot.coco_and_order()
    items = train_items(ids)
    return device, coco, ids, pos, items


def cmd_train(args, stage="train"):
    device, coco, ids, pos, items = setup(args, stage)
    run = OUT / f"{stage}__{args.tag}"
    manifest = open_run(run, make_manifest(args, stage, device, ids, items))
    summaries = {arm: train_arm(run, arm, manifest, items, device) for arm in ARMS}
    if summaries["default"]["initial_trainable_digest"] != summaries["scale_aug"]["initial_trainable_digest"]:
        raise SystemExit("Arms did not start from identical weights")
    return run, manifest, summaries, coco, ids, pos


def cmd_smoke(args):
    args.updates, args.batch, args.accum, args.warmup, args.log_every = args.updates or 2, 1, 1, 1, 1
    run, manifest, summaries, coco, ids, pos = cmd_train(args, stage="smoke")
    differs = summaries["default"]["final_trainable_digest"] != summaries["scale_aug"]["final_trainable_digest"]
    non_default = any(s != 1.0 for s in manifest["scale_schedule"]["scale_aug"])
    eval_ids = pilot.tuning_ids(coco, ids, pos, None, 2)
    device = torch.device(manifest["device"])
    evaluate(run, args.tag, eval_ids, device, coco)
    logs = {arm: [json.loads(l) for l in open(run / "arms" / arm / "train_log.jsonl")] for arm in ARMS}
    checks = {"same_initial_weights": len({s["initial_trainable_digest"] for s in summaries.values()}) == 1
              and summaries["default"]["initial_trainable_digest"] == manifest["initial_trainable_digest"],
              "same_updates_and_lr": [(r["update"], r["lr"]) for r in logs["default"]]
              == [(r["update"], r["lr"]) for r in logs["scale_aug"]],
              "logged_scales_match_schedule": all([r["scale"] for r in logs[a]] == manifest["scale_schedule"][a]
                                                  for a in ARMS),
              "scale_schedule_has_non_default": non_default, "trained_arms_differ": differs,
              "reload_exact": all(s["reload_check"]["pass"] for s in summaries.values()),
              "default_arm_moved": summaries["default"]["final_trainable_digest"] != manifest["initial_trainable_digest"],
              "evaluation_written": (run / f"eval__{args.tag}" / "summary.json").exists()}
    checks["pass"] = all(checks.values())
    pilot.write_new(run / "smoke_checks.json", checks)
    print(json.dumps(checks, indent=1))
    if not checks["pass"]:
        raise SystemExit("Smoke checks failed")


def cmd_evaluate(args):
    run = Path(args.run)
    man = json.loads((run / "manifest.json").read_text())
    device = torch.device(args.device or man["device"])
    coco, ids, pos, _ = pilot.coco_and_order()
    evaluate(run, args.tag, pilot.tuning_ids(coco, ids, pos, args.ids, args.limit), device, coco)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def train_args(p, smoke=False):
        p.add_argument("--tag", required=True)
        p.add_argument("--device")
        p.add_argument("--updates", type=int, default=None if smoke else 2000)
        p.add_argument("--batch", type=int, default=2)
        p.add_argument("--accum", type=int, default=2, help="micro-batches per update")
        p.add_argument("--lr", type=float, default=0.001)
        p.add_argument("--weight-decay", type=float, default=1e-4)
        p.add_argument("--warmup", type=int, default=100)
        p.add_argument("--trainable", nargs="+", default=["fpn", "head"], choices=["fpn", "head"])
        p.add_argument("--scales", type=float, nargs="+", default=DEFAULT_SCALES)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--log-every", type=int, default=50)

    p = sub.add_parser("smoke")
    train_args(p, smoke=True)
    p.set_defaults(fn=cmd_smoke)
    p = sub.add_parser("train")
    train_args(p)
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("evaluate")
    p.add_argument("--run", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--device")
    p.add_argument("--ids", type=int, nargs="*")
    p.add_argument("--limit", type=int)
    p.set_defaults(fn=cmd_evaluate)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
