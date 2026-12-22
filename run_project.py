"""Run the complete small-litter experiment. With no arguments, run the offline CPU demo."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import tempfile


PROJECT = Path(__file__).resolve().parent


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("demo", "full"), default="demo")
    parser.add_argument("--workdir", type=Path, default=PROJECT / "work",
                        help="Location for reusable data and unique output folders.")
    parser.add_argument("--raw", type=Path, help="Use an existing TACO folder containing annotations.json.")
    parser.add_argument("--initial", type=Path, help="Use a local pretrained YOLO11n .pt file in full mode.")
    parser.add_argument("--device", help="Full run: cpu or a CUDA device such as 0. Default: auto.")
    parser.add_argument("--epochs", type=positive_int, help="Training epochs (demo: 1, full: 50).")
    parser.add_argument("--batch", type=positive_int, help="Training batch size (demo: 2, full: 8).")
    parser.add_argument("--repeats", type=positive_int, help="Timed repetitions (demo: 1, full: 3).")
    parser.add_argument("--seed", type=int, default=42, help="Split and training seed.")
    parser.add_argument("--skip-heatmap", action="store_true", help="Skip optional occlusion sensitivity visualization.")
    args = parser.parse_args()
    if args.mode == "demo" and (args.raw or args.initial or args.device not in ("cpu", None)):
        parser.error("--raw, --initial and non-CPU devices are available in full mode.")
    if args.initial and not args.initial.is_file():
        parser.error(f"Local weights do not exist: {args.initial}")
    if args.raw and not (args.raw / "annotations.json").is_file():
        parser.error(f"Expected annotations.json in {args.raw}")
    return args


def run(args: argparse.Namespace) -> Path:
    demo_mode = args.mode == "demo"
    work = args.workdir.resolve()
    raw = args.raw.resolve() if args.raw else work / "raw"
    initial = str(args.initial.resolve()) if args.initial else ("yolo11n.yaml" if demo_mode else "yolo11n.pt")
    device = "cpu" if demo_mode else args.device
    epochs = args.epochs or (1 if demo_mode else 50)
    batch = args.batch or (2 if demo_mode else 8)
    repeats = args.repeats or (1 if demo_mode else 3)
    (work / "runs").mkdir(parents=True, exist_ok=True)
    config = work / "settings"
    config.mkdir(exist_ok=True)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config))
    if demo_mode:
        os.environ["YOLO_OFFLINE"] = "true"
        # Use a local font for the optional training plots, including on a fresh
        # machine where Ultralytics would otherwise request Arial from the web.
        from matplotlib import font_manager
        font_alias = Path(os.environ["YOLO_CONFIG_DIR"]) / "Arial.ttf"
        if not font_alias.exists():
            font_alias.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(font_manager.findfont("DejaVu Sans"), font_alias)

    from src import detector, evaluation, litterdata, heatmap

    run_dir = Path(tempfile.mkdtemp(prefix=f"{args.mode}-{datetime.now():%Y%m%d-%H%M%S}-",
                                    dir=work / "runs"))
    print(f"{args.mode.upper()} | Output directory: {run_dir}", flush=True)
    if demo_mode:
        print("Synthetic shapes and random initial weights. Results check the software only.", flush=True)
        dataset = work / "datasets" / f"synthetic-s{args.seed}"
        summary = litterdata.demo(dataset, args.seed)
    else:
        if args.raw is None:
            litterdata.fetch(raw)
        manifest_hash = litterdata.sha256_file(raw / "annotations.json")
        dataset = work / "datasets" / f"taco-{manifest_hash[:12]}-s{args.seed}"
        summary = litterdata.prepare(raw, dataset, args.seed)
    print("Prepared images:", {s: stats["images"] for s, stats in summary["splits"].items()}, flush=True)
    # Relative download paths (e.g. initial pretrained weights) stay in the
    # working area even when the script is launched by an IDE from another cwd.
    previous_cwd = Path.cwd()
    os.chdir(work)
    try:
        settings = {"mode": args.mode, "dataset": str(dataset), "initial": initial, "device": device,
                    "epochs": epochs, "batch": batch, "seed": args.seed, "warmup": 1, "repeats": repeats}
        (run_dir / "run_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        checkpoint = detector.train(argparse.Namespace(
            project=run_dir, name="train", data=dataset / "data.yaml", initial=initial,
            epochs=epochs, batch=batch, device=device, seed=args.seed, workers=0))
        predictions = run_dir / "predictions"
        detector.predict(argparse.Namespace(weights=checkpoint, data=dataset, split=["val", "test"],
                                            out=predictions, device=device, warmup=1, repeats=repeats))
        threshold = run_dir / "threshold.json"
        evaluation.calibrate(dataset / "annotations/val.json", predictions / "val_predictions.json", threshold)
        evaluation.report(dataset / "annotations/test.json", predictions / "test_predictions.json",
                          threshold, dataset, run_dir / "report")
        if not args.skip_heatmap:
            heatmap.save_heatmap(dataset, predictions / "test_predictions.json", checkpoint,
                                 run_dir / "report", device)
    finally:
        os.chdir(previous_cwd)
    print(f"Report: {run_dir / 'report' / 'summary.csv'}", flush=True)
    return run_dir


if __name__ == "__main__":
    run(parse_args())
