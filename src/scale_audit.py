"""Audit the size and tile coverage of each labeled small box in the test split."""
import argparse
import json
from pathlib import Path
from statistics import median

from detector import tile_windows


def measure(data, out):
    records = json.loads((data / "annotations/test.json").read_bytes())
    photos = {photo["id"]: photo for photo in records["images"]}
    sizes = {"A": [], "B": [], "C": []}
    contained = 0
    for ann in records["annotations"]:
        photo = photos[ann["image_id"]]
        width, height = photo["width"], photo["height"]
        x, y, w, h = ann["bbox"]
        if w * h >= width * height * 0.01:
            continue
        windows = tile_windows(width, height)
        contained += any(left <= x and top <= y and x+w <= right and y+h <= bottom
                         for left, top, right, bottom in windows)
        _, _, tile_width, tile_height = windows[0]
        short_side = min(w, h)
        sizes["A"].append(short_side * 640 / max(width, height))
        sizes["B"].append(short_side * 1280 / max(width, height))
        sizes["C"].append(short_side * 640 / max(tile_width, tile_height))
    summary = {
        "small_boxes": len(sizes["A"]),
        "fully_contained_in_one_or_more_tiles": contained,
        "median_short_side_px": {key: median(values) for key, values in sizes.items()},
        "short_side_below_8_px": {key: sum(v < 8 for v in values) for key, values in sizes.items()}
    }
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    measure(args.data, args.out)
