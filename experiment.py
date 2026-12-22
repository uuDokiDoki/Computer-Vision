import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / 'src' / script), *map(str, args)], cwd=ROOT, check=True)

def main():
    parser = argparse.ArgumentParser(description="Reproduce the three-view TACO experiment")
    parser.add_argument("--data", type=Path, required=True, help="Prepared TACO dataset")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / "experiment/train/weights/best.pt")
    parser.add_argument("--initial", type=Path, help="Train from this COCO checkpoint before testing")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    weights = args.weights.resolve()
    if args.initial:
        run("detector.py", "train", "--data", data / "data.yaml", "--initial", args.initial.resolve(),
            "--epochs", args.epochs, "--batch", 4, "--device", "cpu", "--project", out, "--name", "train")
        weights = out / "train/weights/best.pt"
    run("detector.py", "predict", "--data", data, "--weights", weights, "--out", out / "predictions",
        "--device", "cpu", "--repeats", 1)
    run("evaluation.py", "calibrate", "--gt", data / "annotations/val.json", "--pred",
        out / "predictions/val_predictions.json", "--out", out / "threshold.json")
    run("evaluation.py", "report", "--gt", data / "annotations/test.json", "--pred",
        out / "predictions/test_predictions.json", "--images", data, "--threshold", out / "threshold.json",
        "--out", out / "report")

if __name__ == "__main__":
    main()

