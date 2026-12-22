"""Calibrate on validation images, then compare three paired inference runs on test images."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import statistics
import tempfile
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path


MODES = {"full640": "A  Whole 640", "full1280": "B  Whole 1280", "tiled640": "C  Four tiles"}
THRESHOLDS = [n / 100 for n in range(5, 100, 5)]
SMALL_FRACTION = 0.01
MATCH_IOU = 0.50


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8",
                                     delete=False) as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(stream.name, path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def index_unique(rows, key):
    index = {row[key]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate {key} in input")
    return index


def check_box(box):
    if len(box) != 4 or not all(math.isfinite(x) for x in box) or min(box[2:]) <= 0:
        raise ValueError(f"Invalid pixel XYWH box: {box}")


def load_split(gt_path, pred_path, split):
    coco, run = read_json(gt_path), read_json(pred_path)
    if run.get("split") != split:
        raise ValueError(f"The prediction file must correspond to split '{split}'")
    if not run.get("weights_sha256"):
        raise ValueError("Missing checkpoint fingerprint in the prediction file")
    if run.get("annotation_sha256") and hashlib.sha256(Path(gt_path).read_bytes()).hexdigest() != run["annotation_sha256"]:
        raise ValueError("Ground truth differs from the annotations used for this inference run")
    images = index_unique(coco["images"], "id")
    if not images or [c["id"] for c in coco["categories"]] != [1]:
        raise ValueError("Expected at least one image and the single litter category (id 1)")
    if any(min(im["width"], im["height"]) <= 0 for im in images.values()):
        raise ValueError("Invalid image dimensions")
    targets = defaultdict(list)
    index_unique(coco["annotations"], "id")
    for annotation in coco["annotations"]:
        if annotation["image_id"] not in images or annotation["category_id"] != 1:
            raise ValueError("Annotation has an unknown image or category")
        if annotation.get("iscrowd") or annotation.get("ignore"):
            raise ValueError("Prepare the project's non-crowd, single-class dataset first")
        check_box(annotation["bbox"])
        targets[annotation["image_id"]].append(annotation)
    if not coco["annotations"]:
        raise ValueError(f"The {split} set has no labeled litter")

    modes = {}
    for mode in MODES:
        records = index_unique(run["modes"][mode], "image_id")
        if images.keys() != records.keys():
            raise ValueError(f"{mode} must contain one record for every {split} image")
        for record in records.values():
            if not math.isfinite(record["latency_ms"]) or record["latency_ms"] < 0:
                raise ValueError("Invalid per-image latency")
            for det in record["detections"]:
                check_box(det["bbox"])
                if not 0 <= det["score"] <= 1:
                    raise ValueError("Confidence must be between 0 and 1")
            record["detections"] = sorted(record["detections"],
                                          key=lambda det: -det["score"])[:100]
        modes[mode] = records
    return coco, run, images, targets, modes


def box_iou(a, b):
    x_overlap = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    y_overlap = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    intersection = x_overlap * y_overlap
    return intersection / (a[2] * a[3] + b[2] * b[3] - intersection)


def match(detections, targets):
    """Greedy confidence-order matching. Lower-score boxes cannot change earlier matches."""
    unmatched = {target["id"]: target for target in targets}
    matches = []
    for det in detections:
        best_id, best_iou = None, 0
        for target_id, target in unmatched.items():
            overlap = box_iou(det["bbox"], target["bbox"])
            if overlap > best_iou:
                best_id, best_iou = target_id, overlap
        if best_iou >= MATCH_IOU:
            unmatched.pop(best_id)
        else:
            best_id = None
        matches.append((det, best_id))
    return matches


def calibrate(gt, pred, out):
    _, run, images, targets, modes = load_split(gt, pred, "val")
    matches = [item for image_id, record in modes["full640"].items()
               for item in match(record["detections"], targets[image_id])]
    total_gt = sum(map(len, targets.values()))
    grid = []
    for cutoff in THRESHOLDS:
        selected = [target_id for det, target_id in matches if det["score"] >= cutoff]
        tp = sum(target_id is not None for target_id in selected)
        f1 = 2 * tp / (len(selected) + total_gt)
        grid.append(dict(confidence=cutoff, tp=tp, fp=len(selected) - tp, fn=total_gt - tp, f1=f1))
    best = max(grid, key=lambda row: row["f1"])  # Ascending grid breaks ties toward higher recall.
    artifact = dict(version=1, calibrated_on="val", baseline="full640", confidence=best["confidence"],
                    validation_f1=best["f1"], grid=grid, validation_image_ids=sorted(images),
                    validation_gt_sha256=hashlib.sha256(Path(gt).read_bytes()).hexdigest(),
                    weights_sha256=run["weights_sha256"], settings=run.get("settings", {}))
    write_json(out, artifact)
    print(f"Validation threshold {best['confidence']:.2f}; A F1 {best['f1']:.3f}. Saved {out}")
    return artifact


def coco_ap(coco, records):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    detections = [dict(image_id=image_id, category_id=1, bbox=det["bbox"], score=det["score"])
                  for image_id, record in records.items() for det in record["detections"]]
    if not detections:
        return 0.0
    # COCO evaluation reserves annotation ID 0 to mean no matching box.
    with redirect_stdout(io.StringIO()):
        ground_truth = COCO()
        ground_truth.dataset = dict(coco, info=coco.get("info", {}), annotations=[
            dict(ann, id=i, iscrowd=0, area=ann.get("area", ann["bbox"][2] * ann["bbox"][3]))
            for i, ann in enumerate(coco["annotations"], 1)])
        ground_truth.createIndex()
        evaluation = COCOeval(ground_truth, ground_truth.loadRes(detections), "bbox")
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    return float(evaluation.stats[0])


def compare(coco, images, targets, modes, cutoff):
    summaries, per_image, marked = [], [], {}
    for mode, records in modes.items():
        rows = []
        for image_id in sorted(images):
            image = images[image_id]
            limit = SMALL_FRACTION * image["width"] * image["height"]
            small = {t["id"] for t in targets[image_id] if t["bbox"][2] * t["bbox"][3] < limit}
            detections = [d for d in records[image_id]["detections"] if d["score"] >= cutoff]
            marked[mode, image_id] = matches = match(detections, targets[image_id])
            hits = {target_id for _, target_id in matches if target_id is not None}
            rows.append(dict(image_id=image_id, file_name=image["file_name"], mode=mode,
                             total_gt=len(targets[image_id]), small_gt=len(small),
                             small_hits=len(hits & small), tp=len(hits), fp=len(matches) - len(hits),
                             fn=len(targets[image_id]) - len(hits), latency_ms=records[image_id]["latency_ms"]))
        per_image.extend(rows)
        small_gt = sum(r["small_gt"] for r in rows)
        small_hits = sum(r["small_hits"] for r in rows)
        summaries.append(dict(mode=mode, images=len(rows), confidence=cutoff, small_gt=small_gt,
                              small_hits=small_hits, small_recall=(small_hits / small_gt if small_gt else None),
                              ap50_95=coco_ap(coco, records), fp_per_image=sum(r["fp"] for r in rows) / len(rows),
                              median_ms=statistics.median(r["latency_ms"] for r in rows)))
    return summaries, per_image, marked


def paired_bootstrap(rows, repetitions=2000, seed=42):
    """Bootstrap whole photographs, retaining paired predictions and all their objects."""
    by_mode = {mode: {r['image_id']: r for r in rows if r['mode'] == mode} for mode in MODES}
    ids = sorted(by_mode['full640'])
    if any(set(records) != set(ids) for records in by_mode.values()):
        raise ValueError('All methods must contain the same image IDs')
    rng = random.Random(seed)
    output = []
    for reference, alternative in [('full640', 'full1280'), ('full640', 'tiled640'),
                                   ('full1280', 'tiled640')]:
        base, candidate = by_mode[reference], by_mode[alternative]
        if any(base[i]['small_gt'] != candidate[i]['small_gt'] for i in ids):
            raise ValueError('Ground truth differs across paired methods')
        total = sum(base[i]['small_gt'] for i in ids)
        delta = ((sum(candidate[i]['small_hits'] - base[i]['small_hits'] for i in ids) / total)
                 if total else None)
        samples = []
        for _ in range(repetitions):
            # Keep all boxes and all three views of a resampled photo together.
            sample = rng.choices(ids, k=len(ids))
            denominator = sum(base[i]['small_gt'] for i in sample)
            if denominator:
                samples.append(sum(candidate[i]['small_hits'] - base[i]['small_hits']
                                   for i in sample) / denominator)
        samples.sort()
        def percentile(q):
            position = (len(samples) - 1) * q
            low, high = math.floor(position), math.ceil(position)
            return samples[low] + (samples[high] - samples[low]) * (position - low)
        output.append(dict(reference=reference, alternative=alternative, recall_difference=delta,
                           ci95_low=percentile(.025) if samples else None,
                           ci95_high=percentile(.975) if samples else None,
                           valid_resamples=len(samples), repetitions=repetitions, seed=seed))
    return output


def object_comparison(images, targets, marked):
    """Record paired detection status for every annotated small object."""
    rows = []
    for image_id, image in sorted(images.items()):
        hits = {mode: {target_id for _, target_id in marked[mode, image_id]
                       if target_id is not None} for mode in MODES}
        for target in targets[image_id]:
            x, y, width, height = target['bbox']
            fraction = width * height / (image['width'] * image['height'])
            if fraction >= SMALL_FRACTION:
                continue
            status = {mode: int(target['id'] in hits[mode]) for mode in MODES}
            rows.append(dict(image_id=image_id, annotation_id=target['id'],
                             bbox_area_fraction=fraction, **status,
                             tiled_vs_large=('recovered' if status['tiled640'] and not status['full1280']
                                             else 'lost' if status['full1280'] and not status['tiled640']
                                             else 'same')))
    return rows


def report(gt, pred, threshold, images_dir, out):
    if __package__:
        from .reporting import plot_metrics, draw_examples
    else:
        from reporting import plot_metrics, draw_examples

    coco, run, images, targets, modes = load_split(gt, pred, "test")
    calibration = read_json(threshold)
    if (calibration.get("version") != 1 or calibration.get("calibrated_on") != "val"
            or calibration.get("baseline") != "full640" or calibration.get("confidence") not in THRESHOLDS):
        raise ValueError("Provide the threshold.json written by the calibrate command")
    if run["weights_sha256"] != calibration["weights_sha256"]:
        raise ValueError("The validation and test checkpoints differ")
    if calibration.get("settings", {}) != run.get("settings", {}):
        raise ValueError("Validation and test inference settings differ")
    if set(images).intersection(calibration["validation_image_ids"]):
        raise ValueError("Test and validation splits share original image IDs")
    summaries, rows, marked = compare(coco, images, targets, modes, calibration["confidence"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        write_csv(stage / "summary.csv", summaries)
        write_csv(stage / "per_image.csv", rows)
        paired = paired_bootstrap(rows)
        write_csv(stage / "paired_recall_bootstrap.csv", paired)
        objects = object_comparison(images, targets, marked)
        if objects:
            write_csv(stage / "small_object_comparison.csv", objects)
        plot_metrics(summaries, MODES, stage / "comparison.png")
        selected = draw_examples(images, targets, rows, marked, MODES, Path(images_dir), stage / "examples.jpg")
        write_json(stage / "summary.json", dict(checkpoint=run["weights_sha256"], device=run.get("device"),
                   shared_confidence=calibration["confidence"], small_box_fraction=SMALL_FRACTION,
                   match_iou=MATCH_IOU, example_image_ids=selected, results=summaries,
                   paired_recall_bootstrap=paired))
        for path in stage.iterdir():
            os.replace(path, out / path.name)
    print(f"Saved paired metrics, image-level counts, timing, plot and examples in {out}")
    return summaries


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("calibrate", "report"):
        parser = commands.add_parser(name)
        parser.add_argument("--gt", type=Path, required=True, help="Prepared COCO annotations for this split")
        parser.add_argument("--pred", type=Path, required=True, help="Prediction JSON for this split")
        parser.add_argument("--out", type=Path, required=True, help="Threshold JSON or report directory")
        if name == "report":
            parser.add_argument("--threshold", type=Path, required=True)
            parser.add_argument("--images", type=Path, required=True, help="Prepared dataset root")
    args = cli.parse_args()
    if args.command == "calibrate":
        calibrate(args.gt, args.pred, args.out)
    else:
        report(args.gt, args.pred, args.threshold, args.images, args.out)


if __name__ == "__main__":
    main()

