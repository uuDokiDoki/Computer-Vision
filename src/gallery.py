"""Build an offline, interactive comparison of the two reported test cases."""
import argparse
import base64
import io
import json
from pathlib import Path
from PIL import Image, ImageOps

def build(experiment, data, output):
    report = json.loads((experiment / "report/summary.json").read_bytes())
    pred = json.loads((experiment / "predictions/test_predictions.json").read_bytes())
    gt = json.loads((data / "annotations/test.json").read_bytes())
    samples = []
    for image_id in report["example_image_ids"]:
        info = next(i for i in gt["images"] if i["id"] == image_id)
        with Image.open(data / info["file_name"]) as im:
            preview = ImageOps.contain(im.convert("RGB"), (1100,700))
        stream = io.BytesIO()
        preview.save(stream, "JPEG", quality=89)
        modes = {"Labels":[a["bbox"] for a in gt["annotations"] if a["image_id"] == image_id]}
        for key, records in pred["modes"].items():
            record = next(r for r in records if r["image_id"] == image_id)
            modes[key] = [d["bbox"] for d in record["detections"] if d["score"] >= report["shared_confidence"]]
        samples.append({"id":image_id, "source":info.get("flickr_url"), "image":base64.b64encode(stream.getvalue()).decode("ascii"),
                        "width":info["width"], "height":info["height"], "boxes":modes})
    template = (Path(__file__).with_name("viewer_template.html")).read_text(encoding="utf-8-sig")
    output.write_text(template.replace("/*DATA*/null",json.dumps(samples)).replace("CONFIDENCE",f"{report['shared_confidence']:.2f}"),encoding="utf-8")

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment",type=Path,default=Path("experiment"))
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=Path("index.html"))
    args=parser.parse_args()
    build(args.experiment,args.data,args.out)
