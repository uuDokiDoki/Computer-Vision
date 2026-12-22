"""Run the three trained views on one photograph and export a labeled contact sheet."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

from src.detector import detect_image, MODES


def compare(photo, weights, threshold_file, output):
    with Image.open(photo) as source:
        original = ImageOps.exif_transpose(source).convert("RGB")
    bgr = np.ascontiguousarray(np.asarray(original)[:, :, ::-1])
    model = YOLO(str(weights))
    cutoff = json.loads(threshold_file.read_bytes())["confidence"]
    thumb = ImageOps.contain(original, (500, 380))
    canvas = Image.new("RGB", (1536, 432), "white")
    pen = ImageDraw.Draw(canvas)
    for index, mode in enumerate(MODES):
        predictions = [det for det in detect_image(model, bgr, mode, "cpu") if det["score"] >= cutoff]
        left = 512*index + (512-thumb.width)//2
        top = 34 + (380-thumb.height)//2
        canvas.paste(thumb, (left, top))
        sx, sy = thumb.width/original.width, thumb.height/original.height
        for det in predictions:
            x, y, w, h = det["bbox"]
            pen.rectangle((left+x*sx, top+y*sy, left+(x+w)*sx, top+(y+h)*sy), outline="#00ffe6", width=2)
        pen.text((512*index+8, 10), f"{mode}    |    {len(predictions)} predictions", fill="#12373b")
    pen.text((8, 412), f"Shared confidence cutoff {cutoff:.2f}   |   Cyan: predicted litter", fill="#12373b")
    canvas.save(output)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--weights", type=Path, default=root/"experiment/train/weights/best.pt")
    parser.add_argument("--threshold", type=Path, default=root/"experiment/threshold.json")
    parser.add_argument("--out", type=Path, default=Path("comparison.jpg"))
    args = parser.parse_args()
    compare(args.photo, args.weights, args.threshold, args.out)
