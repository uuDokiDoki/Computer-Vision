"""Occlusion sensitivity for one actual detector prediction.

Each cell shows the drop in the original box's matched confidence when that
region is replaced by gray. This measures sensitivity, not segmentation.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .detector import detect_image, read_bgr
from .evaluation import box_iou


def save_heatmap(dataset, prediction_file, weights, output, device=None, grid=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ultralytics import YOLO

    dataset, output = Path(dataset), Path(output)
    predictions = json.loads(Path(prediction_file).read_text(encoding="utf-8"))
    images = {x["id"]: x for x in json.loads(
        (dataset / "annotations" / "test.json").read_text(encoding="utf-8"))["images"]}
    candidates = [(d["score"], row["image_id"], d) for row in predictions["modes"]["full640"]
                  for d in row["detections"]]
    output.mkdir(parents=True, exist_ok=True)
    if not candidates:
        (output / "heatmap_unavailable.txt").write_text(
            "No predictions above the candidate floor; no heatmap could be generated.\n", encoding="utf-8")
        return None
    _, image_id, target = max(candidates, key=lambda item: item[0])
    original = read_bgr(dataset, images[image_id])
    height, width = original.shape[:2]
    model = YOLO(str(Path(weights).resolve()))
    baseline = target["score"]
    values = np.zeros((grid, grid), dtype=float)
    for row in range(grid):
        for col in range(grid):
            altered = original.copy()
            altered[row * height // grid:(row + 1) * height // grid,
                    col * width // grid:(col + 1) * width // grid] = 114
            detections = detect_image(model, altered, "full640", device)
            matched = [item["score"] for item in detections
                       if box_iou(item["bbox"], target["bbox"]) >= 0.5]
            values[row, col] = baseline - max(matched, default=0.0)

    limit = max(float(np.abs(values).max()), 1e-8)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    axes[0].imshow(original[:, :, ::-1])
    x, y, w, h = target["bbox"]
    axes[0].add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="lime", linewidth=2))
    axes[0].set_title(f"Prediction, confidence {baseline:.3f}")
    im = axes[1].imshow(values, cmap="coolwarm", vmin=-limit, vmax=limit,
                        interpolation="nearest")
    axes[1].set_title("Confidence drop by masked cell")
    axes[2].imshow(original[:, :, ::-1])
    axes[2].imshow(values, cmap="coolwarm", vmin=-limit, vmax=limit,
                   interpolation="nearest", alpha=0.5, extent=(0, width, height, 0))
    axes[2].set_title("Sensitivity overlay")
    for axis in axes:
        axis.axis("off")
    fig.colorbar(im, ax=axes, fraction=.025, label="Baseline confidence − masked confidence")
    path = output / f"occlusion_image_{image_id}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    (output / f"occlusion_image_{image_id}.json").write_text(json.dumps({
        "image_id": image_id, "method": "4x4 gray occlusion, full640",
        "target_bbox_xywh": target["bbox"], "baseline_confidence": baseline,
        "match_iou": 0.5, "confidence_drops": values.tolist(),
        "note": "Qualitative sensitivity of one selected prediction; not a segmentation mask."
    }, indent=2), encoding="utf-8")
    print(f"Occlusion visualization: {path}")
    return path
