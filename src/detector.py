"""Train one single-class detector, then time three views of each original photograph."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import tempfile
import time

import numpy as np
from PIL import Image, ImageOps


MODES = ("full640", "full1280", "tiled640")
SCORE_FLOOR = 0.001
NMS_IOU = 0.50
MAX_DET = 100


def tile_windows(width, height):
    """Four edge-aligned, half-open windows; adjacent windows share ~20% of a tile."""
    if width < 1 or height < 1:
        raise ValueError("Image dimensions must be positive.")
    # ceil(dimension / (2 - .2)) = ceil(5 * dimension / 9).
    tile_w = (5 * width + 8) // 9
    tile_h = (5 * height + 8) // 9
    return [
        (x, y, x + tile_w, y + tile_h)
        for y in (0, height - tile_h)
        for x in (0, width - tile_w)
    ]


def merge_tiles(boxes):
    """Greedy class-agnostic NMS in original-image coordinates (xyxy, score)."""
    if not len(boxes):
        return boxes
    widths = np.maximum(0, boxes[:, 2] - boxes[:, 0])
    heights = np.maximum(0, boxes[:, 3] - boxes[:, 1])
    areas = widths * heights
    order = np.argsort(-boxes[:, 4], kind="stable")
    keep = []
    while order.size and len(keep) < MAX_DET:
        first = order[0]
        keep.append(first)
        others = order[1:]
        left_top = np.maximum(boxes[first, :2], boxes[others, :2])
        right_bottom = np.minimum(boxes[first, 2:4], boxes[others, 2:4])
        overlap = np.maximum(0, right_bottom - left_top)
        intersection = overlap[:, 0] * overlap[:, 1]
        union = areas[first] + areas[others] - intersection
        iou = intersection / np.maximum(union, np.finfo(np.float32).eps)
        order = others[iou <= NMS_IOU]
    return boxes[keep]


def detect_image(model, bgr, mode, device):
    """Return COCO xywh detections for one already-decoded original."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}")
    height, width = bgr.shape[:2]
    tiled = mode == "tiled640"
    windows = tile_windows(width, height) if tiled else [(0, 0, width, height)]
    target = 1280 if mode == "full1280" else 640
    projected = []
    for x0, y0, x1, y1 in windows:
        crop = np.ascontiguousarray(bgr[y0:y1, x0:x1])
        result = model.predict(
            source=crop, imgsz=target, rect=False, batch=1, device=device,
            conf=SCORE_FLOOR, iou=NMS_IOU, max_det=MAX_DET, half=False,
            augment=False, verbose=False, save=False,
        )[0]
        # Ultralytics already maps letterboxed detections back to each crop.
        boxes = result.boxes.data[:, :5].detach().cpu().numpy().copy()
        boxes[:, [0, 2]] += x0
        boxes[:, [1, 3]] += y0
        projected.append(boxes)
    boxes = np.concatenate(projected, axis=0)
    if tiled:
        boxes = merge_tiles(boxes)
    return [
        {"bbox": [float(x), float(y), float(x2 - x), float(y2 - y)], "score": float(score)}
        for x, y, x2, y2, score in boxes
        if x2 > x and y2 > y
    ]


def read_bgr(root, image_info):
    """Read one prepared image outside the timed region and check its annotation frame."""
    path = root / image_info["file_name"]
    with Image.open(path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        if rgb.size != (image_info["width"], image_info["height"]):
            raise ValueError(f"Image/annotation size mismatch: {path}")
        return np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1])


def sync_device(torch_device):
    if torch_device.type == "cuda":
        import torch
        torch.cuda.synchronize(torch_device)
    elif torch_device.type == "mps":
        import torch
        torch.mps.synchronize()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            json.dump(value, tmp, allow_nan=False, separators=(",", ":"))
        except BaseException:
            tmp.close()
            temp_path.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def train(args):
    from ultralytics import YOLO

    root = args.project.resolve()
    existing = root / args.name
    if existing.exists():
        raise FileExistsError(f"Training run already exists at {existing}. Choose a new --name.")
    if not args.data.is_file():
        raise FileNotFoundError(f"Prepare the data first. Missing {args.data}")
    model = YOLO(args.initial)
    model.train(
        data=str(args.data.resolve()), imgsz=640, epochs=args.epochs, batch=args.batch,
        project=str(root), name=args.name, device=args.device, seed=args.seed,
        workers=args.workers, deterministic=True, rect=False,
    )
    checkpoint = Path(model.trainer.best)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Training finished without a best checkpoint at {checkpoint}")
    print(f"Use this checkpoint for all three modes: {checkpoint}")
    return checkpoint


def predict_split(model, args, split, weights_hash, environment):
    root = args.data.resolve()
    ann_path = root / "annotations" / f"{split}.json"
    infos = json.loads(ann_path.read_text(encoding="utf-8"))["images"]
    if not infos:
        raise ValueError(f"Empty image split: {ann_path}")

    first_image = read_bgr(root, infos[0])
    for _ in range(args.warmup):
        for mode in MODES:
            detect_image(model, first_image, mode, args.device)
    actual_device = model.predictor.device
    sync_device(actual_device)
    if actual_device.type == "cuda":
        import torch
        device_name = torch.cuda.get_device_name(actual_device)
    else:
        device_name = platform.processor() or str(actual_device)
    modes = {mode: [] for mode in MODES}

    for index, info in enumerate(infos):
        bgr = read_bgr(root, info)
        # Rotate the order so no mode is systematically the first on every image.
        offset = index % len(MODES)
        for mode in MODES[offset:] + MODES[:offset]:
            durations = []
            for _ in range(args.repeats):
                sync_device(actual_device)
                start = time.perf_counter_ns()
                detections = detect_image(model, bgr, mode, args.device)
                sync_device(actual_device)
                durations.append((time.perf_counter_ns() - start) / 1e6)
            modes[mode].append({
                "image_id": info["id"], "latency_ms": statistics.median(durations),
                "detections": detections,
            })
        if (index + 1) % 25 == 0 or index + 1 == len(infos):
            print(f"{split}: {index + 1}/{len(infos)}", flush=True)
    record = {
        "split": split, "weights_sha256": weights_hash, "device": str(actual_device),
        "annotation_sha256": sha256_file(ann_path),
        "environment": {**environment, "device_name": device_name},
        "settings": {
            "candidate_floor": SCORE_FLOOR, "nms_iou": NMS_IOU, "max_det": MAX_DET,
            "tile_overlap": 0.2, "square_letterbox": True, "batch": 1, "fp16": False,
            "warmup": args.warmup, "repeats": args.repeats,
            "latency": "milliseconds per decoded original, including preprocessing, inference and merge",
        },
        "modes": modes,
    }
    destination = args.out / f"{split}_predictions.json"
    write_json(destination, record)
    print(f"Predictions: {destination.resolve()}")
    return destination


def predict(args):
    import torch
    import ultralytics
    from ultralytics import YOLO

    if not args.weights.is_file():
        raise FileNotFoundError(f"Expected a trained local checkpoint: {args.weights}")
    model = YOLO(str(args.weights.resolve()))
    if model.task != "detect" or len(model.names) != 1:
        raise ValueError("Use the single-class detection checkpoint from the training run.")
    checkpoint_hash = sha256_file(args.weights)
    environment = {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "ultralytics": ultralytics.__version__, "system": platform.platform(),
        "processor": platform.processor(),
    }
    for split in dict.fromkeys(args.split):
        predict_split(model, args, split, checkpoint_hash, environment)


def positive(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer.")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    fit = command.add_parser("train", help="Fit one model on the original training images")
    fit.add_argument("--data", type=Path, default=Path("data/prepared/data.yaml"))
    fit.add_argument("--project", type=Path, default=Path("runs"))
    fit.add_argument("--name", default="train")
    fit.add_argument("--initial", default="yolo11n.pt", help="Pretrained weights or YOLO11n architecture YAML for an offline smoke test")
    fit.add_argument("--epochs", type=positive, default=50)
    fit.add_argument("--batch", type=positive, default=8)
    fit.add_argument("--workers", type=int, default=0, help="Data loader workers (0 is simple on Windows)")
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--device", help="cpu, 0 for the first CUDA GPU, or omit for automatic selection")
    fit.set_defaults(action=train)

    run = command.add_parser("predict", help="Benchmark the same checkpoint in all three modes")
    run.add_argument("--data", type=Path, default=Path("data/prepared"))
    run.add_argument("--weights", type=Path, default=Path("runs/train/weights/best.pt"))
    run.add_argument("--out", type=Path, default=Path("runs"))
    run.add_argument("--split", nargs="+", choices=("val", "test"), default=["val", "test"])
    run.add_argument("--warmup", type=positive, default=1, help="Untimed runs per mode before each split")
    run.add_argument("--repeats", type=positive, default=1, help="Use median latency across these repetitions per original")
    run.add_argument("--device", help="cpu, 0 for the first CUDA GPU, or omit for automatic selection")
    run.set_defaults(action=predict)
    args = parser.parse_args()
    if args.command == "train" and args.workers < 0:
        parser.error("--workers must be nonnegative.")
    args.action(args)


if __name__ == "__main__":
    main()
