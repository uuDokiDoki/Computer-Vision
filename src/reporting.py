"""Figures for the paired small-litter experiment, generated from measured test data."""

from pathlib import Path


def plot_metrics(summaries, modes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
    colors = ["#287B79", "#455EA8", "#BE542A"]
    markers = ["o", "s", "^"]
    for row, color, marker in zip(summaries, colors, markers):
        recall = row["small_recall"]
        label = f"{modes[row['mode']]}  ({row['small_hits']}/{row['small_gt']} found)"
        ax.scatter([row["median_ms"]], [recall if recall is not None else float("nan")],
                   color=color, marker=marker, label=label, s=90, alpha=0.82, edgecolor="white")
    if not summaries[0]["small_gt"]:
        ax.text(0.5, 0.5, "No small ground-truth boxes in this split",
                transform=ax.transAxes, ha="center")
    ax.set(title="Small litter recovered vs. time per original image",
           xlabel="Median latency per original image (ms)", ylabel="Small-object recall",
           ylim=(-0.04, 1.04))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def select_examples(rows):
    """Prefer the largest measured gain and largest downside of C relative to B."""
    by_mode = {(r["mode"], r["image_id"]): r for r in rows}
    candidates = sorted(r["image_id"] for r in rows if r["mode"] == "full1280")
    def difference(image_id, key):
        return by_mode["tiled640", image_id][key] - by_mode["full1280", image_id][key]

    first = max(candidates, key=lambda i: (difference(i, "small_hits"), -difference(i, "fp"),
                                            by_mode["full1280", i]["small_gt"]))
    selected = [first]
    remaining = [i for i in candidates if i != first]
    if remaining:
        selected.append(max(remaining, key=lambda i: (difference(i, "fp"), -difference(i, "small_hits"),
                                                       by_mode["full1280", i]["small_gt"])))
    return selected, by_mode


def draw_examples(images, targets, rows, marked, modes, root, path):
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    selected, by_mode = select_examples(rows)
    cell_w, image_h, head_h, meta_h = 340, 270, 64, 36
    cell_h = image_h + head_h + meta_h
    canvas = Image.new("RGB", (4 * cell_w, len(selected) * cell_h + 52), "white")
    paint = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=18)
    text_font = ImageFont.load_default(size=15)
    gt_color, tp_color, fp_color = "#00E3EE", "#58F06A", "#FF683B"
    root = Path(root).resolve()
    for row_idx, image_id in enumerate(selected):
        info = images[image_id]
        source = (root / info["file_name"]).resolve()
        if not source.is_relative_to(root):
            raise ValueError("Image filename must be inside the dataset")
        with Image.open(source) as im:
            original = im.convert("RGB")
        if original.size != (info["width"], info["height"]):
            raise ValueError(f"Image {image_id} dimensions differ from the annotations")
        preview = ImageOps.contain(original, (cell_w - 12, image_h - 4))
        sx, sy = preview.width / original.width, preview.height / original.height
        row_top = row_idx * cell_h
        for col, mode in enumerate(["gt", *modes]):
            left = col * cell_w
            ox = left + (cell_w - preview.width) // 2
            oy = row_top + head_h + (image_h - preview.height) // 2
            canvas.paste(preview, (ox, oy))
            if mode == "gt":
                boxes = [(a["bbox"], gt_color) for a in targets[image_id]]
                caption = f"Image {image_id}  /  {len(boxes)} labeled"
                label = "Ground truth"
            else:
                boxes = [(d["bbox"], tp_color if gt_id is not None else fp_color)
                         for d, gt_id in marked[mode, image_id]]
                values = by_mode[mode, image_id]
                caption = (f"Small {values['small_hits']}/{values['small_gt']}  /  "
                           f"FP {values['fp']}  /  {values['latency_ms']:.1f} ms")
                label = modes[mode]
            paint.text((left + 8, row_top + 24), label, fill="#1C3837", font=title_font)
            for (x, y, w, h), color in boxes:
                paint.rectangle((ox + x * sx, oy + y * sy, ox + (x + w) * sx, oy + (y + h) * sy),
                                outline=color, width=2)
            paint.text((left + 8, row_top + head_h + image_h + 7), caption,
                       fill="#384B4A", font=text_font)
    paint.text((10, len(selected) * cell_h + 14),
               "Cyan: ground truth       Green: matched prediction       Orange: false positive",
               fill="#273F3D", font=text_font)
    canvas.save(path, quality=92)
    return selected
