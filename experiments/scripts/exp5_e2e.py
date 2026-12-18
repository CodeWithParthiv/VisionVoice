"""Experiment 5 - end-to-end latency per stage, cold-start time and memory.

Pipelines (all local, batch size 1, mode=describe):
  baseline    : BLIP-base, no grounding, caption-only prompt, Qwen2.5-1.5B, MMS-VITS
  visionvoice : GIT-base-coco, DETR tags + verification, Qwen2.5-1.5B, MMS-VITS
GPU on 60 images (first 10 discarded as warm-up), CPU on 12 images (first 2 discarded).
"""
import time, gc, os
import numpy as np, pandas as pd, torch, psutil
from common import load_split, load_images, save_json, RES, env_info
from visionvoice.pipeline import VisionVoice

split = load_split("eval")

# ---- timing experiments must run on AC power (laptop GPUs throttle hard on battery)
import time as _t
from power_state import power_state
_deadline = _t.time() + 1800
while not power_state()["on_ac"] and _t.time() < _deadline:
    print("waiting for AC power...", flush=True); _t.sleep(30)
POWER = power_state(); print("power:", POWER, flush=True)
images = load_images(split)
CONFIGS = {
    "baseline": dict(captioner="blip-base", grounder=None, llm="qwen2.5-1.5b", tts="mms-vits", tags=False, verify=False),
    "visionvoice": dict(captioner="git-base-coco", grounder="detr", llm="qwen2.5-1.5b", tts="mms-vits", tags=True, verify=True),
}
rows, summary = [], []
for device in ["cuda", "cpu"]:
    for name, c in CONFIGS.items():
        if device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            torch.cuda.is_available = lambda: False   # force every component onto CPU
        else:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        rss0 = psutil.Process().memory_info().rss
        t0 = time.perf_counter()
        vv = VisionVoice(c["captioner"], c["grounder"], c["llm"], c["tts"])
        load_s = time.perf_counter() - t0
        resident = torch.cuda.memory_allocated() / 2**20 if device == "cuda" else 0
        n, warm = (60, 10) if device == "cuda" else (12, 2)
        for k, im in enumerate(images[200:200 + n]):
            r = vv.run(im, mode="describe", use_tags=c["tags"], verify=c["verify"], seed=k, word_limit=50)
            if k >= warm:
                rows.append({"device": device, "pipeline": name, "k": k, **r.timings,
                             "audio_s": len(r.audio) / r.sr, "retries": r.verification.get("retries", 0)})
        peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0
        d = pd.DataFrame([x for x in rows if x["device"] == device and x["pipeline"] == name])
        summary.append({"device": device, "pipeline": name, "load_s": round(load_s, 1),
                        "resident_vram_MB": round(resident), "peak_vram_MB": round(peak),
                        "rss_delta_MB": round((psutil.Process().memory_info().rss - rss0) / 2**20),
                        **{f"{k}_s": round(d[k].mean(), 3) for k in ["caption", "grounding", "llm", "verify", "tts", "total"]},
                        "total_p95_s": round(d["total"].quantile(0.95), 3), "audio_s": round(d["audio_s"].mean(), 2)})
        print(summary[-1], flush=True)
        del vv; gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
pd.DataFrame(rows).to_csv(RES / "exp5_e2e_per_image.csv", index=False)
pd.DataFrame(summary).to_csv(RES / "exp5_e2e.csv", index=False)
save_json({"env": env_info(), "power": POWER, "summary": summary}, "exp5_e2e.json")
