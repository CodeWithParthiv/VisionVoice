"""Experiment 1b - clean re-measurement of captioning latency.

E1 measured latency while other jobs (model downloads) competed for RAM, which inflated
some CPU timings. This script re-times every captioner in isolation: 5 warm-up calls,
then 100 GPU / 20 CPU timed calls, reporting mean, median and std. CPU threads fixed to 8.
"""
import time, gc
import numpy as np, pandas as pd, torch
from common import load_split, load_images, RES, save_json, env_info
from visionvoice.captioning import Captioner, CAPTIONERS

torch.set_num_threads(8)

# ---- timing experiments must run on AC power (laptop GPUs throttle hard on battery)
import time as _t
from power_state import power_state
_deadline = _t.time() + 1800
while not power_state()["on_ac"] and _t.time() < _deadline:
    print("waiting for AC power...", flush=True); _t.sleep(30)
POWER = power_state(); print("power:", POWER, flush=True)
images = load_images(load_split("eval"))
rows = []
for name in CAPTIONERS:
    for device, n in [("cuda", 100), ("cpu", 20)]:
        cap = Captioner(name, device=device, fp16=(device == "cuda"))
        for im in images[:5]:
            cap.caption(im)
        lat = []
        for im in images[300:300 + n]:
            if device == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter(); cap.caption(im)
            if device == "cuda": torch.cuda.synchronize()
            lat.append(time.perf_counter() - t0)
        lat = np.array(lat) * 1000
        rows.append({"model": name, "device": device, "n": n, "mean_ms": round(lat.mean(), 1),
                     "median_ms": round(float(np.median(lat)), 1), "std_ms": round(lat.std(), 1)})
        print(rows[-1], flush=True)
        del cap; gc.collect(); torch.cuda.empty_cache()
pd.DataFrame(rows).to_csv(RES / "exp1b_caption_latency.csv", index=False)
save_json({"env": env_info(), "power": POWER, "rows": rows}, "exp1b_caption_latency.json")
