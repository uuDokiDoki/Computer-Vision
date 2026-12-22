"""Compare overlapping and non-overlapping four-tile views at a fixed pixel budget."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from ultralytics import YOLO
from src.detector import detect_image, merge_tiles, read_bgr
from supplement import EXP, score

def windows(width,height,overlap):
    w,h=(math.ceil(n/(2-overlap)) for n in (width,height))
    return [(x,y,x+w,y+h) for y in (0,height-h) for x in (0,width-w)]

def predict(model,image,rects):
    boxes=[]
    for x,y,r,b in rects:
        for d in detect_image(model,np.ascontiguousarray(image[y:b,x:r]),"full640","cpu"):
            u,v,w,h=d["bbox"]
            boxes.append((u+x,v+y,u+x+w,v+y+h,d["score"]))
    result=merge_tiles(np.asarray(boxes,dtype=np.float32).reshape(-1,5))
    return [{"bbox":[float(x),float(y),float(r-x),float(b-y)],"score":float(s)} for x,y,r,b,s in result]

def main(data):
    test=json.loads((data/"annotations/test.json").read_bytes())
    model=YOLO(str(EXP/"train/weights/best.pt"))
    baseline=json.loads((EXP/"predictions/test_predictions.json").read_bytes())
    all_results={.20:{row["image_id"]:row["detections"] for row in baseline["modes"]["tiled640"]},0:{},.40:{}}
    for info in test["images"]:
        image=read_bgr(data,info)
        for ratio in (0,.40):
            all_results[ratio][info["id"]]=predict(model,image,windows(info["width"],info["height"],ratio))
    out=EXP/"supplement";out.mkdir(exist_ok=True)
    with (out/"overlap.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["overlap","hits","small","unmatched","photos"])
        for ratio in sorted(all_results):
            hits,total,fp=score(test,all_results[ratio],.15)
            writer.writerow([ratio,hits,total,fp,len(test["images"])])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);main(p.parse_args().data)
