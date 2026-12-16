import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# VisionDraw geometric dataset generator
# Output: 64x64 grayscale, white outline on black background.
SIZE = 64
HI = 192
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "datasets" / "geometric_shapes"

CLASSES = [
    "circle", "ellipse", "semicircle", "quarter_circle", "ring",
    "triangle", "right_triangle", "inverted_triangle", "equilateral_triangle", "isosceles_triangle",
    "square", "rectangle", "rounded_rectangle", "parallelogram", "rhombus", "trapezoid", "kite",
    "pentagon", "hexagon", "heptagon", "octagon", "nonagon", "decagon",
    "gear", "cube", "cylinder", "cone", "pyramid", "hexagram", "bowtie",
    "hourglass", "teardrop", "clover", "4_point_star", "5_point_star", "6_point_star",
    "7_point_star", "8_point_star", "10_point_star", "12_point_star",
    "cross", "x_shape", "chevron", "arrow_up", "arrow_down", "arrow_left",
    "arrow_right", "double_arrow", "crescent", "heart"
]


def regular_polygon(cx, cy, radius, n, rotation, rng, jitter=0.0):
    points = []
    for i in range(n):
        angle = rotation + 2 * math.pi * i / n
        r = radius * (1 + rng.uniform(-jitter, jitter))
        points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    return points


def star_points(cx, cy, radius, n, rotation, inner):
    return [
        (cx + (radius if i % 2 == 0 else radius * inner) * math.cos(rotation + math.pi * i / n),
         cy + (radius if i % 2 == 0 else radius * inner) * math.sin(rotation + math.pi * i / n))
        for i in range(2 * n)
    ]


def draw_shape(name, d, rng):
    cx = HI / 2 + rng.uniform(-5, 5)
    cy = HI / 2 + rng.uniform(-5, 5)
    rx = rng.uniform(55, 66)
    ry = rng.uniform(55, 66)
    width = rng.randint(7, 10)

    def line(points):
        d.line(points, fill=255, width=width, joint="curve")

    def polygon(points):
        line(points + [points[0]])

    def ellipse(bounds):
        d.ellipse(bounds, outline=255, width=width)

    if name == "circle":
        r = rng.uniform(56, 65)
        ellipse((cx-r, cy-r, cx+r, cy+r))
    elif name == "ellipse":
        ellipse((cx-rx, cy-ry*.78, cx+rx, cy+ry*.78))
    elif name == "semicircle":
        d.arc((cx-rx, cy-ry, cx+rx, cy+ry), 180, 360, fill=255, width=width)
        line([(cx-rx, cy), (cx+rx, cy)])
    elif name == "quarter_circle":
        r = min(rx, ry)
        start = rng.choice([0, 90, 180, 270])
        d.arc((cx-r, cy-r, cx+r, cy+r), start, start+90, fill=255, width=width)
        a1, a2 = math.radians(start), math.radians(start+90)
        line([(cx, cy), (cx+r*math.cos(a1), cy+r*math.sin(a1))])
        line([(cx, cy), (cx+r*math.cos(a2), cy+r*math.sin(a2))])
    elif name == "ring":
        r = rng.uniform(57, 65)
        q = r*rng.uniform(.4, .58)
        ellipse((cx-r, cy-r, cx+r, cy+r))
        ellipse((cx-q, cy-q, cx+q, cy+q))
    elif name == "triangle":
        polygon([(cx-rx*.9,cy+ry*.65),(cx+rng.uniform(-12,12),cy-ry),(cx+rx*.9,cy+ry*.65)])
    elif name == "right_triangle":
        polygon([(cx-rx,cy+ry),(cx-rx,cy-ry),(cx+rx,cy+ry)])
    elif name == "inverted_triangle":
        polygon([(cx-rx,cy-ry*.55),(cx+rx,cy-ry*.55),(cx,cy+ry)])
    elif name == "equilateral_triangle":
        polygon(regular_polygon(cx,cy,62,3,-math.pi/2,rng))
    elif name == "isosceles_triangle":
        b = rx*rng.uniform(.65,.85)
        polygon([(cx,cy-ry),(cx+b,cy+ry),(cx-b,cy+ry)])
    elif name == "square":
        s = rng.uniform(54,63)
        polygon([(cx-s,cy-s),(cx+s,cy-s),(cx+s,cy+s),(cx-s,cy+s)])
    elif name == "rectangle":
        a,b = rng.uniform(65,70),rng.uniform(40,48)
        polygon([(cx-a,cy-b),(cx+a,cy-b),(cx+a,cy+b),(cx-a,cy+b)])
    elif name == "rounded_rectangle":
        a,b = rng.uniform(64,70),rng.uniform(40,48)
        d.rounded_rectangle((cx-a,cy-b,cx+a,cy+b),radius=rng.randint(12,22),outline=255,width=width)
    elif name == "parallelogram":
        sh = rng.uniform(25,38)
        polygon([(cx-rx+sh,cy-ry),(cx+rx,cy-ry),(cx+rx-sh,cy+ry),(cx-rx,cy+ry)])
    elif name == "rhombus":
        a,b = rng.uniform(48,60),rng.uniform(58,66)
        polygon([(cx,cy-b),(cx+a,cy),(cx,cy+b),(cx-a,cy)])
    elif name == "trapezoid":
        top = rng.uniform(.4,.65)
        polygon([(cx-rx*top,cy-ry),(cx+rx*top,cy-ry),(cx+rx,cy+ry),(cx-rx,cy+ry)])
    elif name == "kite":
        polygon([(cx,cy-ry),(cx+rx*.72,cy-ry*.05),(cx,cy+ry),(cx-rx*.72,cy-ry*.05)])
    elif name in ("pentagon","hexagon","heptagon","octagon","nonagon","decagon"):
        n = {"pentagon":5,"hexagon":6,"heptagon":7,"octagon":8,"nonagon":9,"decagon":10}[name]
        polygon(regular_polygon(cx,cy,62,n,rng.uniform(-math.pi,math.pi),rng,.006))
    elif name == "gear":
        pts=[]
        teeth=rng.choice([8,10,12])
        for i in range(teeth*4):
            a=-math.pi/2+2*math.pi*i/(teeth*4)
            r=62 if i%4 in (0,3) else 51
            pts.append((cx+r*math.cos(a),cy+r*math.sin(a)))
        polygon(pts)
        r=20
        d.ellipse((cx-r,cy-r,cx+r,cy+r),outline=255,width=width)
    elif name == "cube":
        # Isometric wireframe cube.
        top=(cx,cy-48); left=(cx-48,cy-20); right=(cx+48,cy-20)
        mid=(cx,cy+8); bl=(cx-48,cy+36); br=(cx+48,cy+36); bottom=(cx,cy+64)
        line([left,top,right,mid,left])
        line([left,bl,bottom,br,right])
        line([mid,bottom])
    elif name == "cylinder":
        a,b=56,18
        d.arc((cx-a,cy-b-38,cx+a,cy+b-38),180,360,fill=255,width=width)
        line([(cx-a,cy-38),(cx-a,cy+38)])
        line([(cx+a,cy-38),(cx+a,cy+38)])
        d.arc((cx-a,cy+20,cx+a,cy+56),0,180,fill=255,width=width)
        d.arc((cx-a,cy+20,cx+a,cy+56),180,360,fill=255,width=width)
    elif name == "cone":
        apex=(cx,cy-65)
        left=(cx-58,cy+42); right=(cx+58,cy+42)
        line([apex,left]); line([apex,right])
        d.arc((cx-58,cy+20,cx+58,cy+62),0,180,fill=255,width=width)
    elif name == "pyramid":
        apex=(cx,cy-62); left=(cx-60,cy+30); right=(cx+60,cy+30); front=(cx,cy+62)
        line([apex,left,front,apex]); line([apex,right,front])
        line([left,right])
    elif name == "hexagram":
        p1=star_points(cx,cy,65,3,-math.pi/2,.0)
        p2=star_points(cx,cy,65,3,math.pi/2,.0)
        polygon(p1); polygon(p2)
    elif name == "bowtie":
        polygon([(cx-rx,cy-ry*.65),(cx+rx,cy+ry*.65),(cx+rx,cy-ry*.65),(cx-rx,cy+ry*.65)])
    elif name == "hourglass":
        polygon([(cx-rx,cy-ry),(cx+rx,cy-ry),(cx-rx,cy+ry),(cx+rx,cy+ry)])
    elif name == "teardrop":
        pts=[]
        for i in range(100):
            t=2*math.pi*i/100
            # Rounded lower body narrowing to a top point.
            x=math.sin(t)*(1-math.cos(t))*.5
            y=-math.cos(t)
            pts.append((cx+x*125,cy+y*65))
        polygon(pts)
    elif name == "clover":
        pts=[]
        for i in range(240):
            t=2*math.pi*i/240
            r=48+17*math.cos(4*t)
            pts.append((cx+r*math.cos(t),cy+r*math.sin(t)))
        polygon(pts)
    elif name.endswith("_point_star"):
        n=int(name.split("_")[0])
        polygon(star_points(cx,cy,62,n,-math.pi/2,rng.uniform(.38,.52)))
    elif name == "cross":
        t=20
        polygon([(cx-t,cy-ry),(cx+t,cy-ry),(cx+t,cy-t),(cx+rx,cy-t),
                 (cx+rx,cy+t),(cx+t,cy+t),(cx+t,cy+ry),(cx-t,cy+ry),
                 (cx-t,cy+t),(cx-rx,cy+t),(cx-rx,cy-t),(cx-t,cy-t)])
    elif name == "x_shape":
        t=18
        polygon([(cx-rx,cy-ry+t),(cx-rx+t,cy-ry),(cx,cy-t),(cx+rx-t,cy-ry),
                 (cx+rx,cy-ry+t),(cx+t,cy),(cx+rx,cy+ry-t),(cx+rx-t,cy+ry),
                 (cx,cy+t),(cx-rx+t,cy+ry),(cx-rx,cy+ry-t),(cx-t,cy)])
    elif name == "chevron":
        polygon([(cx-rx,cy-ry*.65),(cx-rx*.35,cy-ry*.65),(cx+rx*.5,cy),
                 (cx-rx*.35,cy+ry*.65),(cx-rx,cy+ry*.65),(cx-rx*.15,cy)])
    elif name.startswith("arrow_"):
        p=[(cx,cy-ry),(cx+rx*.62,cy-ry*.22),(cx+rx*.25,cy-ry*.22),
           (cx+rx*.25,cy+ry),(cx-rx*.25,cy+ry),(cx-rx*.25,cy-ry*.22),
           (cx-rx*.62,cy-ry*.22)]
        deg={"up":0,"right":90,"down":180,"left":270}[name[6:]]
        a=math.radians(deg); ca,sa=math.cos(a),math.sin(a)
        polygon([(cx+(x-cx)*ca-(y-cy)*sa,cy+(x-cx)*sa+(y-cy)*ca) for x,y in p])
    elif name == "double_arrow":
        polygon([(cx,cy-ry),(cx+rx*.62,cy-ry*.35),(cx+rx*.25,cy-ry*.35),
                 (cx+rx*.25,cy+ry*.35),(cx+rx*.62,cy+ry*.35),(cx,cy+ry),
                 (cx-rx*.62,cy+ry*.35),(cx-rx*.25,cy+ry*.35),
                 (cx-rx*.25,cy-ry*.35),(cx-rx*.62,cy-ry*.35)])
    elif name == "crescent":
        r=62; off=r*rng.uniform(.30,.43)
        outer=[]; inner=[]
        for i in range(101):
            a=math.radians(55+250*i/100)
            outer.append((cx+r*math.cos(a),cy+r*math.sin(a)))
            inner.append((cx+off+r*.88*math.cos(a),cy+r*.88*math.sin(a)))
        polygon(outer+inner[::-1])
    elif name == "heart":
        pts=[]
        sx,sy=rng.uniform(3.4,3.8),rng.uniform(3.4,3.8)
        for i in range(120):
            t=2*math.pi*i/120
            x=16*math.sin(t)**3
            y=13*math.cos(t)-5*math.cos(2*t)-2*math.cos(3*t)-math.cos(4*t)
            pts.append((cx+x*sx,cy-y*sy))
        polygon(pts)
    else:
        raise ValueError(f"Unknown class: {name}")


def make_image(name, rng):
    image=Image.new("L",(HI,HI),0)
    draw_shape(name,ImageDraw.Draw(image),rng)
    image=image.rotate(rng.uniform(-8,8),resample=Image.Resampling.BICUBIC,fillcolor=0)
    return np.asarray(image.resize((SIZE,SIZE),Image.Resampling.LANCZOS),dtype=np.uint8)


def generate_preview(rng):
    preview=OUT/"preview"
    preview.mkdir(parents=True,exist_ok=True)
    for name in CLASSES:
        sheet=Image.new("L",(3*88,88),0)
        for i in range(3):
            tile=Image.fromarray(make_image(name,rng)).resize((72,72),Image.Resampling.NEAREST)
            sheet.paste(tile,(i*88+8,8))
        sheet.save(preview/f"{name}.png")

    cell_w,cell_h=176,132
    contact=Image.new("RGB",(5*cell_w,10*cell_h),(22,22,22))
    d=ImageDraw.Draw(contact)
    for idx,name in enumerate(CLASSES):
        x=(idx%5)*cell_w; y=(idx//5)*cell_h
        d.rectangle((x+2,y+2,x+cell_w-2,y+cell_h-2),outline=(90,90,90))
        for j in range(3):
            tile=Image.fromarray(make_image(name,rng)).resize((48,48),Image.Resampling.NEAREST)
            contact.paste(tile.convert("RGB"),(x+8+j*52,y+8))
        d.text((x+8,y+105),name,fill=(255,255,255))
    contact.save(preview/"CONTACT_SHEET.png")
    print(f"Preview saved to: {preview}")
    print("Open CONTACT_SHEET.png and check the 50 labels.")


def generate_full(samples_per_class,seed):
    total=len(CLASSES)*samples_per_class
    OUT.mkdir(parents=True,exist_ok=True)
    x_path,y_path=OUT/"images.npy",OUT/"labels.npy"
    X=np.lib.format.open_memmap(x_path,mode="w+",dtype=np.uint8,shape=(total,SIZE,SIZE))
    Y=np.lib.format.open_memmap(y_path,mode="w+",dtype=np.int64,shape=(total,))
    rng=random.Random(seed)
    k=0
    for label,name in enumerate(CLASSES):
        print(f"[{label+1:02d}/50] {name}: generating {samples_per_class:,} images")
        for _ in range(samples_per_class):
            X[k]=make_image(name,rng)
            Y[k]=label
            k+=1
        X.flush(); Y.flush()
    metadata={
        "classes":CLASSES,"samples_per_class":samples_per_class,
        "total_images":total,"image_size":SIZE,"seed":seed,
        "format":"uint8 grayscale, white outline on black",
        "source":"synthetic geometric shape generator"
    }
    (OUT/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    (OUT/"classes.json").write_text(json.dumps({i:n for i,n in enumerate(CLASSES)},indent=2),encoding="utf-8")
    print(f"Dataset complete: {total:,} images")
    print(f"Saved to: {OUT}")


def main():
    parser=argparse.ArgumentParser(description="Generate VisionDraw's 50-class geometric dataset.")
    parser.add_argument("--preview",action="store_true",help="Generate preview only (default).")
    parser.add_argument("--full",action="store_true",help="Generate the full dataset.")
    parser.add_argument("--samples-per-class",type=int,default=5000)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()

    if len(CLASSES)!=50 or len(set(CLASSES))!=50:
        raise RuntimeError(f"Expected 50 unique classes, found {len(CLASSES)}")
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"classes.json").write_text(json.dumps({i:n for i,n in enumerate(CLASSES)},indent=2),encoding="utf-8")

    if args.full:
        if args.samples_per_class<1:
            parser.error("--samples-per-class must be at least 1")
        generate_full(args.samples_per_class,args.seed)
    else:
        generate_preview(random.Random(args.seed))


if __name__=="__main__":
    main()
