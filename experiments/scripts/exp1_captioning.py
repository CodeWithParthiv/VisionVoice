"""Experiment 1 - captioning back-end comparison on 500 COCO val2017 images.

Quality: BLEU-1..4, METEOR, ROUGE-L, CIDEr, CLIPScore, RefCLIPScore
Cost:    batch-1 latency on GPU (100 imgs) and CPU (25 imgs), peak VRAM, parameter count
"""
import time, gc
import numpy as np, pandas as pd, torch
from common import load_split, load_images, batched, save_json, RES, ClipScorer, coco_metrics, env_info
from visionvoice.captioning import Captioner, CAPTIONERS

split = load_split("eval")
images = load_images(split)
refs = {s["image_id"]: s["captions"] for s in split}
scorer = ClipScorer()
img_feats = scorer.img(images)

rows, all_caps = [], {}
for name in CAPTIONERS:
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter(); cap = Captioner(name, device="cuda"); load_s = time.perf_counter() - t0
    nparams = sum(p.numel() for p in cap.model.parameters()) / 1e6
    caps = []
    for b in batched(images, 16):
        caps += cap.caption(b)
    preds = {s["image_id"]: c for s, c in zip(split, caps)}
    all_caps[name] = preds
    # batch-1 GPU latency (after 5 warm-up calls)
    for im in images[:5]: cap.caption(im)
    lat = []
    for im in images[:100]:
        torch.cuda.synchronize(); t0 = time.perf_counter(); cap.caption(im); torch.cuda.synchronize()
        lat.append(time.perf_counter() - t0)
    vram = torch.cuda.max_memory_allocated() / 2**20
    del cap; gc.collect(); torch.cuda.empty_cache()
    # CPU latency (fp32)
    cpu = Captioner(name, device="cpu", fp16=False)
    cpu.caption(images[0])
    lat_cpu = []
    for im in images[100:125]:
        t0 = time.perf_counter(); cpu.caption(im); lat_cpu.append(time.perf_counter() - t0)
    del cpu; gc.collect()

    m = coco_metrics(preds, refs)
    cs, rcs = scorer.refclipscore(img_feats, caps, [refs[s["image_id"]] for s in split])
    row = {"model": name, "params_M": round(nparams, 1), **{k: round(v * 100, 2) for k, v in m.items()},
           "CLIPScore": round(cs.mean() * 100, 2), "RefCLIPScore": round(rcs.mean() * 100, 2),
           "gpu_ms": round(np.mean(lat) * 1000, 1), "gpu_ms_std": round(np.std(lat) * 1000, 1),
           "cpu_ms": round(np.mean(lat_cpu) * 1000, 1), "cpu_ms_std": round(np.std(lat_cpu) * 1000, 1),
           "peak_vram_MB": round(vram), "load_s": round(load_s, 1),
           "avg_words": round(np.mean([len(c.split()) for c in caps]), 2)}
    print(row, flush=True)
    rows.append(row)
    pd.DataFrame({"image_id": list(preds), "caption": list(preds.values()),
                  "clipscore": cs, "refclipscore": rcs}).to_csv(RES / f"captions_{name}.csv", index=False)

# human reference as an upper bound for CLIPScore (caption #1 vs other four refs)
human = [s["captions"][0] for s in split]
cs, rcs = scorer.refclipscore(img_feats, human, [s["captions"][1:] for s in split])
rows.append({"model": "human (ref #1)", "CLIPScore": round(cs.mean() * 100, 2),
             "RefCLIPScore": round(rcs.mean() * 100, 2)})
pd.DataFrame(rows).to_csv(RES / "exp1_captioning.csv", index=False)
save_json({"env": env_info(), "rows": rows}, "exp1_captioning.json")
print(pd.DataFrame(rows).to_string())
