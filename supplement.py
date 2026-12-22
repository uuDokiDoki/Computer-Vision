"""Test an intermediate resolution and compare validation-calibrated review budgets."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from src.detector import read_bgr
from src.evaluation import match, THRESHOLDS
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "experiment"

def score(data, predictions, threshold):
    labels = {}
    for ann in data["annotations"]:
        labels.setdefault(ann["image_id"], []).append(ann)
    hits = missed_predictions = small_count = 0
    for photo in data["images"]:
        targets = labels.get(photo["id"], [])
        small = {a["id"] for a in targets if a["area"] < .01 * photo["width"] * photo["height"]}
        small_count += len(small)
        keep = sorted((d for d in predictions[photo["id"]] if d["score"] >= threshold),
                      key=lambda d: -d["score"])
        for _, identity in match(keep, targets):
            hits += identity in small
            missed_predictions += identity is None
    return hits, small_count, missed_predictions

def main(data_root, out):
    out.mkdir(parents=True, exist_ok=True)
    splits = {s: json.loads((data_root/"annotations"/(s+".json")).read_bytes()) for s in ("val","test")}
    model = YOLO(str(EXP/"train/weights/best.pt"))
    def infer(image):
        result = model.predict(image,imgsz=960,rect=False,conf=.001,iou=.5,max_det=100,device="cpu",verbose=False)[0]
        boxes = result.boxes.data.cpu().numpy()
        return [{"bbox":[float(x),float(y),float(r-x),float(b-y)],"score":float(conf)} for x,y,r,b,conf,_ in boxes]
    infos=sorted(splits["test"]["images"],key=lambda item:item["id"])
    infer(read_bgr(data_root,infos[0]))
    intermediate={};times=[]
    for photo in infos:
        image=read_bgr(data_root,photo)
        start=perf_counter()
        intermediate[photo["id"]]=infer(image)
        times.append(1000*(perf_counter()-start))
    hits,total,fp=score(splits["test"],intermediate,.15)
    result={"photos":len(infos),"hits":hits,"small":total,"unmatched":fp,"median_ms":median(times)}
    (out/"whole960.json").write_text(json.dumps(result,indent=2))
    records={}
    for split in splits:
        doc=json.loads((EXP/"predictions"/(split+"_predictions.json")).read_bytes())
        records[split]={mode:{r["image_id"]:r["detections"] for r in rows} for mode,rows in doc["modes"].items()}
    rows=[]
    for mode in ("full640","full1280","tiled640"):
        # Use validation labels alone to choose the lowest cutoff meeting the budget.
        for cutoff in THRESHOLDS:
            vh,vt,vf=score(splits["val"],records["val"][mode],cutoff)
            if vf<=len(splits["val"]["images"]):
                break
        else:
            raise ValueError("No feasible validation threshold")
        th,tt,tf=score(splits["test"],records["test"][mode],cutoff)
        rows.append(dict(mode=mode,threshold=cutoff,val_fp=vf,val_photos=len(splits["val"]["images"]),
                         hits=th,small=tt,test_fp=tf,test_photos=len(infos)))
    with (out/"review_budget.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(result,rows)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=EXP/"supplement")
    args=parser.parse_args();main(args.data,args.out)
