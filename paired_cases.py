"""Select one median-sized example per paired outcome and show the same crop in each column."""
import argparse,csv,json
from pathlib import Path
from statistics import median
from PIL import Image, ImageOps, ImageDraw, ImageFont
from src.evaluation import match
ROOT=Path(__file__).resolve().parent
def main(data):
    exp=ROOT/"experiment"; out=exp/"supplement";out.mkdir(exist_ok=True)
    gt=json.loads((data/"annotations/test.json").read_bytes())
    images={p["id"]:p for p in gt["images"]};anns={a["id"]:a for a in gt["annotations"]}
    raw=json.loads((exp/"predictions/test_predictions.json").read_bytes())["modes"]
    det={m:{r["image_id"]:r["detections"] for r in raw[m]} for m in ("full1280","tiled640")}
    rows=list(csv.DictReader((exp/"report/small_object_comparison.csv").open(encoding="utf-8-sig")))
    used={96,327}; chosen=[]
    canvas=Image.new("RGB",(1200,1000),"white");pen=ImageDraw.Draw(canvas)
    font=ImageFont.load_default(size=23)
    for col,title in enumerate(("Manual label","B: Whole 1280","C: Four tiles")):
        pen.text((col*400+12,2),title,fill="black",font=font)
    for row,(b,c) in enumerate(((0,1),(1,0),(1,1),(0,0))):
        group=[r for r in rows if int(r["full1280"])==b and int(r["tiled640"])==c]
        center=median(float(r["bbox_area_fraction"]) for r in group)
        example=min((r for r in group if int(r["image_id"]) not in used),key=lambda r:abs(float(r["bbox_area_fraction"])-center))
        i=int(example["image_id"]);k=int(example["annotation_id"]);used.add(i);info=images[i]
        with Image.open(data/info["file_name"]) as source: photo=source.convert("RGB")
        target=anns[k]["bbox"];x,y,w,h=target; W,H=photo.size
        # Keep the crop in frame and use identical image pixels for all views.
        cw=min(W,max(100,4*w,6*h));ch=min(H,cw*.52)
        ch=max(min(H,2*h),ch)
        left=max(0,min(W-cw,x+w/2-cw/2));top=max(0,min(H-ch,y+h/2-ch/2))
        crop=tuple(map(round,(left,top,left+cw,top+ch))); view=photo.crop(crop)
        tile=ImageOps.contain(view,(388,188));sx=tile.width/view.width;sy=tile.height/view.height
        chosen.append(dict(image=i,annotation=k,area_percent=100*float(example["bbox_area_fraction"]),B=b,C=c,group_size=len(group)))
        for col,mode in enumerate(("gt","full1280","tiled640")):
            dx=400*col+(400-tile.width)//2;dy=38+row*239+(188-tile.height)//2;canvas.paste(tile,(dx,dy))
            label=f"Image {i}";box=target;color="#00e5ff"
            if col:
                matches=match(sorted((v for v in det[mode][i] if v["score"]>=.15),key=lambda v:-v["score"]),[a for a in gt["annotations"] if a["image_id"]==i])
                hit=next((v for v,j in matches if j==k),None)
                box=hit["bbox"] if hit else None;color="#00ff60"
                label=f"Matched ({hit['score']:.2f})" if hit else "Missed"
            if box:
                xx,yy,ww,hh=box
                pen.rectangle((dx+max(0,xx-crop[0])*sx,dy+max(0,yy-crop[1])*sy,dx+min(view.width,xx+ww-crop[0])*sx,dy+min(view.height,yy+hh-crop[1])*sy),outline=color,width=3)
            pen.text((400*col+12,229+row*239),label,fill="black",font=font)
    canvas.save(out/"paired_cases.jpg",quality=94);(out/"paired_cases.json").write_text(json.dumps(chosen,indent=2));print(chosen)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);main(p.parse_args().data)

