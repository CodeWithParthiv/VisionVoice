"""Sample a disjoint CALIBRATION split from COCO val2017 and download the images.

Output: data/eval_split.json  -> list of {image_id, file_name, captions[5], objects[]}
        data/images/*.jpg
"""
import json, random, time, urllib.request
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
N, SEED, OFFSET = 300, 42, 500

caps = json.load(open(DATA / "annotations/captions_val2017.json"))
inst = json.load(open(DATA / "annotations/instances_val2017.json"))
cat_name = {c["id"]: c["name"] for c in inst["categories"]}

by_img_caps = defaultdict(list)
for a in caps["annotations"]:
    by_img_caps[a["image_id"]].append(a["caption"].strip())
by_img_objs = defaultdict(set)
for a in inst["annotations"]:
    by_img_objs[a["image_id"]].add(cat_name[a["category_id"]])

# only images that have at least one annotated object (needed for hallucination metric)
imgs = [i for i in caps["images"] if by_img_objs[i["id"]]]
imgs.sort(key=lambda x: x["id"])
random.Random(SEED).shuffle(imgs)
sel = imgs[OFFSET:OFFSET + N]  # disjoint from eval split

out_dir = DATA / "calib_images"
out_dir.mkdir(exist_ok=True)
split = []
for k, im in enumerate(sel):
    dst = out_dir / im["file_name"]
    for attempt in range(6):
        if dst.exists() and dst.stat().st_size > 1000:
            break
        try:
            urllib.request.urlretrieve(im["coco_url"], dst)
        except Exception as e:
            print("retry", im["file_name"], e); time.sleep(2)
    split.append({"image_id": im["id"], "file_name": im["file_name"],
                  "width": im["width"], "height": im["height"],
                  "captions": by_img_caps[im["id"]][:5],
                  "objects": sorted(by_img_objs[im["id"]])})
    if k % 50 == 0:
        print(k, flush=True)

json.dump(split, open(DATA / "calib_split.json", "w"), indent=1)
json.dump(sorted(cat_name.values()), open(DATA / "coco_categories.json", "w"))
print("done", len(split))
