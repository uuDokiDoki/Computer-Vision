"""Fetch TACO, prepare a single-class detection dataset, or generate an offline fixture."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageOps


RELEASE = "3844bcd3535cd12ec0218494d1d79f1372f553cc"
METADATA_URL = f"https://raw.githubusercontent.com/pedropro/TACO/{RELEASE}/data/annotations.json"
METADATA_SHA256 = "812c2e3f0d336b437f276597715de2abb08bb8a641599c45f593d233ec66457b"
ARCHIVE_PAGE = "https://zenodo.org/records/3587843"
SPLITS = ("train", "val", "test")
CATEGORIES = [{"id": 1, "name": "litter", "supercategory": "litter"}]


def write_json(path: Path, data: dict) -> None:
    """Replace a manifest only after the complete JSON has been written."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as temp:
        pending = Path(temp.name)
        try:
            json.dump(data, temp, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        except BaseException:
            temp.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def source_path(root: Path, file_name: str) -> Path:
    """Accept only relative image paths that remain inside the selected raw folder."""
    root = root.resolve()
    target = (root / file_name).resolve()
    if Path(file_name).is_absolute() or not target.is_relative_to(root) or target == root:
        raise ValueError(f"Invalid image path in metadata: {file_name!r}")
    return target


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_image(path: Path) -> None:
    with Image.open(path) as image:
        image.verify()


def download(url: str, destination: Path, verify) -> None:
    """Validate a private temporary download before publishing it to the cache."""
    if not url.startswith("https://"):
        raise ValueError(f"Expected an HTTPS image or metadata URL: {url}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        try:
            verify(destination)
            return
        except (OSError, ValueError, SyntaxError):
            pass
    for attempt in range(3):
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
            pending = Path(temp.name)
        try:
            request = Request(url, headers={"User-Agent": "Mozilla/5.0 (TACO student research)"})
            with urlopen(request, timeout=30) as response, pending.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
            verify(pending)
            os.replace(pending, destination)
            return
        except (URLError, OSError, ValueError, SyntaxError) as error:
            if attempt == 2:
                raise RuntimeError(f"Could not download or validate {url}: {error}") from error
            time.sleep(attempt + 1)
        finally:
            pending.unlink(missing_ok=True)


def fetch(raw: Path, limit: int | None = None, jobs: int = 4) -> None:
    """Fetch official originals. A subset manifest is published only after all selected images exist."""
    raw = Path(raw).resolve()
    raw.mkdir(parents=True, exist_ok=True)
    cache = raw / "annotations.official.json"
    if (raw / "annotations.json").exists() and not cache.exists():
        raise ValueError("This folder already contains local annotations. Use prepare, or fetch into a new folder.")
    if limit is not None and limit < 3:
        raise ValueError("--limit must be at least 3 for a three-way split.")
    if jobs < 1:
        raise ValueError("--jobs must be positive.")

    def verify_metadata(path: Path) -> None:
        if sha256_file(path) != METADATA_SHA256:
            raise ValueError("The annotation checksum does not match the pinned TACO release.")

    download(METADATA_URL, cache, verify_metadata)
    full = json.loads(cache.read_bytes())
    selected = sorted(full["images"], key=lambda image: image["id"])[:limit]
    # Resolve/create parent folders in one thread. Windows weak realpath can see
    # inconsistent paths while another thread is creating the same batch folder.
    paths = {}
    for record in selected:
        target = source_path(raw, record["file_name"])
        target.parent.mkdir(parents=True, exist_ok=True)
        paths[record["id"]] = target

    def get_image(record: dict) -> None:
        download(record["flickr_url"], paths[record["id"]], verify_image)

    try:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            # Keep the queue bounded so a failed source or an interrupt does not
            # leave hundreds of already-submitted requests running in the background.
            batch_size = jobs * 2
            for start in range(0, len(selected), batch_size):
                batch = selected[start:start + batch_size]
                for count, _ in enumerate(pool.map(get_image, batch), start + 1):
                    if count % 50 == 0 or count == len(selected):
                        print(f"Fetched or verified {count}/{len(selected)} originals.", flush=True)
    except RuntimeError as error:
        raise RuntimeError(
            f"{error}\nCompleted images are cached. Retry fetch, or extract the authors' "
            f"archive ({ARCHIVE_PAGE}) and run prepare on the folder containing annotations.json."
        ) from error
    ids = {image["id"] for image in selected}
    write_json(raw / "annotations.json", {
        "info": {**full["info"], "release_commit": RELEASE, "selected_images": len(ids)},
        "licenses": full.get("licenses", []), "categories": full["categories"], "images": selected,
        "annotations": [ann for ann in full["annotations"] if ann["image_id"] in ids],
    })


def assign_splits(raw: Path, records: list[dict], seed: int) -> dict[int, str]:
    """Keep byte-identical originals together and assign whole groups using a fixed shuffle."""
    groups: dict[str, list[int]] = defaultdict(list)
    for record in sorted(records, key=lambda image: image["id"]):
        path = source_path(raw, record["file_name"])
        if not path.is_file():
            raise FileNotFoundError(f"Missing original {path}. Finish fetch or supply the complete archive.")
        groups[sha256_file(path)].append(record["id"])
    if len(groups) < 3:
        raise ValueError("At least three distinct original images are required.")
    ordered = list(groups.values())
    random.Random(seed).shuffle(ordered)
    n = len(records)
    held_out = max(1, round(n * 0.15))
    goals = [n - 2 * held_out, held_out, held_out]
    assignment = {}
    index = 0
    for split_index, split in enumerate(SPLITS):
        count = 0
        # Reserve one full group for each later split. Identical originals may make
        # exact 70/15/15 image counts impossible, so record the actual counts below.
        stop = len(ordered) - (len(SPLITS) - 1 - split_index)
        while index < stop and (count < goals[split_index] or split == "test"):
            group = ordered[index]
            assignment.update(dict.fromkeys(group, split))
            index += 1
            count += len(group)
    return assignment


def convert_image(source: Path, target: Path, record: dict) -> tuple[int, int]:
    """Normalize EXIF orientation so annotation coordinates and all image readers agree."""
    with Image.open(source) as original:
        upright = ImageOps.exif_transpose(original)
        ref_width, ref_height = record["width"], record["height"]
        if min(ref_width, ref_height) <= 0:
            raise ValueError(f"Invalid annotated dimensions for {source.name}.")
        width, height = upright.size
        # A mirror can provide a uniformly resized original. A changed aspect
        # ratio is ambiguous (e.g. crop or rotation) and must not silently distort labels.
        aspect_ratio_change = (width / height) / (ref_width / ref_height)
        if not 0.99 <= aspect_ratio_change <= 1.01:
            raise ValueError(
                f"Geometry mismatch for {source}: upright {width}x{height}, "
                f"annotations {ref_width}x{ref_height}. Check the original image."
            )
        if original.format == "JPEG" and original.getexif().get(274, 1) == 1 and original.mode == "RGB":
            shutil.copyfile(source, target)
        else:
            upright.convert("RGB").save(target, "JPEG", quality=95, subsampling=0)
    return width, height


def convert_boxes(annotations: list[dict], image: dict, width: int, height: int) -> tuple[list, list]:
    boxes, labels = [], []
    sx, sy = width / image["width"], height / image["height"]
    for annotation in annotations:
        if annotation.get("iscrowd", 0):
            raise ValueError("This single-instance YOLO protocol does not support COCO crowd regions.")
        x, y, w, h = annotation["bbox"]
        if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError(f"Invalid bbox for annotation {annotation['id']}.")
        x1, y1 = max(0.0, x * sx), max(0.0, y * sy)
        x2, y2 = min(float(width), (x + w) * sx), min(float(height), (y + h) * sy)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Annotation {annotation['id']} falls outside the original image.")
        w, h = x2 - x1, y2 - y1
        boxes.append({"id": annotation["id"], "image_id": image["id"], "category_id": 1,
                      "bbox": [x1, y1, w, h], "area": w * h, "iscrowd": 0})
        labels.append(f"0 {(x1 + w / 2) / width:.9f} {(y1 + h / 2) / height:.9f} "
                      f"{w / width:.9f} {h / height:.9f}\n")
    return boxes, labels


def write_yaml(path: Path, final_root: Path) -> None:
    # JSON strings are valid YAML and safely quote Windows paths and Unicode.
    root = json.dumps(final_root.as_posix(), ensure_ascii=False)
    path.write_text(f"path: {root}\ntrain: images/train\nval: images/val\n"
                    "test: images/test\nnames:\n  0: litter\n", encoding="utf-8")


def prepare(raw: Path, out: Path, seed: int = 42) -> dict:
    raw, out = Path(raw).resolve(), Path(out).resolve()
    metadata = raw / "annotations.json"
    source = json.loads(metadata.read_bytes())
    records = source["images"]
    image_ids = {image["id"] for image in records}
    if len(image_ids) != len(records) or not all(type(i) is int and i >= 0 for i in image_ids):
        raise ValueError("Image IDs must be unique nonnegative integers.")
    annotations = defaultdict(list)
    for row_id, ann in enumerate(source["annotations"], start=1):
        if ann["image_id"] not in image_ids:
            raise ValueError(f"Unknown image at annotation {ann['id']}.")
        # TACO repeats some source IDs. Assign unique positive COCO row IDs without dropping boxes.
        ann = dict(ann, id=row_id)
        annotations[ann["image_id"]].append(ann)
    signature = {"source_sha256": sha256_file(metadata), "seed": seed}
    receipt = out / "split_summary.json"
    if out.exists() and any(out.iterdir()):
        if receipt.is_file():
            existing = json.loads(receipt.read_bytes())
            if all(existing.get(k) == v for k, v in signature.items()):
                for split in SPLITS:
                    manifest = json.loads((out / "annotations" / f"{split}.json").read_bytes())
                    for image in manifest["images"]:
                        jpg = source_path(out, image["file_name"])
                        label = out / "labels" / split / f"{image['id']}.txt"
                        if not jpg.is_file() or not label.is_file():
                            raise FileNotFoundError(f"Incomplete prepared dataset at {out}. Choose a new --out.")
                write_yaml(out / "data.yaml", out)
                return existing
        raise FileExistsError(f"Output already has data from a different preparation: {out}. Choose a new --out.")
    assignment = assign_splits(raw, records, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".litter-prepare-", dir=out.parent) as temp:
        stage = Path(temp) / "prepared"
        (stage / "annotations").mkdir(parents=True)
        stats = {}
        for split in SPLITS:
            (stage / "images" / split).mkdir(parents=True)
            (stage / "labels" / split).mkdir(parents=True)
            coco = {"info": {"description": source.get("info", {}).get("description", "TACO")},
                    "licenses": source.get("licenses", []),
                    "images": [], "categories": CATEGORIES, "annotations": []}
            small_count = 0
            for image in sorted(records, key=lambda record: record["id"]):
                image_id = image["id"]
                if assignment[image_id] != split:
                    continue
                image_file = f"images/{split}/{image_id}.jpg"
                width, height = convert_image(source_path(raw, image["file_name"]), stage / image_file, image)
                source_meta = {key: image[key] for key in ("license", "flickr_url") if key in image}
                coco["images"].append({**source_meta, "id": image_id, "file_name": image_file,
                                       "width": width, "height": height, "source_file_name": image["file_name"]})
                boxes, labels = convert_boxes(annotations[image_id], image, width, height)
                (stage / "labels" / split / f"{image_id}.txt").write_text("".join(labels), encoding="utf-8")
                coco["annotations"].extend(boxes)
                small_count += sum(box["area"] < 0.01 * width * height for box in boxes)
            write_json(stage / "annotations" / f"{split}.json", coco)
            stats[split] = {"images": len(coco["images"]), "boxes": len(coco["annotations"]),
                            "small_boxes": small_count}
        summary = {**signature, "source": source.get("info", {}), "splits": stats,
                   "split_unit": "original image; exact byte duplicates kept in the same split"}
        write_json(stage / "split_summary.json", summary)
        write_yaml(stage / "data.yaml", out)
        if out.exists():
            out.rmdir()  # Only an empty output folder can be replaced.
        stage.rename(out)
    return summary


def demo(out: Path, seed: int = 42) -> dict:
    """Create a deterministic 20-image synthetic fixture; never use it for research results."""
    with tempfile.TemporaryDirectory(prefix="synthetic-litter-") as temp:
        raw = Path(temp)
        images, annotations = [], []
        rng = random.Random(1964)
        for image_id in range(20):
            width, height = (480, 320) if image_id % 2 == 0 else (320, 480)
            image = Image.new("RGB", (width, height), (50 + image_id, 72, 63))
            draw = ImageDraw.Draw(image)
            for w, h, color in ((14, 14, "#fcb72b"), (65, 46, "#ebede3")):
                x, y = rng.randrange(width - w), rng.randrange(height - h)
                draw.rectangle((x, y, x + w - 1, y + h - 1), fill=color)
                annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": 1,
                                    "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
            name = f"scene_{image_id}.jpg"
            image.save(raw / name, quality=90)
            images.append({"id": image_id, "file_name": name, "width": width, "height": height})
        write_json(raw / "annotations.json", {"info": {"description": "Synthetic smoke-test shapes"},
                   "images": images, "annotations": annotations, "categories": CATEGORIES})
        return prepare(raw, out, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_cmd = commands.add_parser("fetch", help="Download official TACO originals; safe to retry.")
    fetch_cmd.add_argument("--raw", type=Path, default=Path("data/raw"))
    fetch_cmd.add_argument("--limit", type=int, help="Fetch the first N IDs, for a download test only.")
    fetch_cmd.add_argument("--jobs", type=int, default=4)
    prep_cmd = commands.add_parser("prepare", help="Convert a local TACO folder to YOLO and COCO.")
    prep_cmd.add_argument("--raw", type=Path, default=Path("data/raw"))
    demo_cmd = commands.add_parser("demo", help="Make a tiny offline dataset of synthetic shapes.")
    for command, default in ((prep_cmd, "data/prepared"), (demo_cmd, "data/demo")):
        command.add_argument("--out", type=Path, default=Path(default))
        command.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.raw, args.limit, args.jobs)
    else:
        summary = demo(args.out, args.seed) if args.command == "demo" else prepare(args.raw, args.out, args.seed)
        print(json.dumps(summary["splits"], indent=2))


if __name__ == "__main__":
    main()


