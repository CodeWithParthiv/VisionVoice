"""Experiment 4b - TTS real-time factor re-measured on AC power.

E4's quality metrics (WER/CER/SQUIM) are unaffected by power state, but its RTF numbers were
taken while the laptop ran on battery with the GPU throttled. This re-times synthesis only:
3 warm-up calls, then 30 narratives per engine and device.
"""
import json, time, gc
import numpy as np, pandas as pd, torch
from common import RES, save_json, env_info
from power_state import power_state
from visionvoice.tts import make_tts, TTS_BACKENDS

_deadline = time.time() + 1800
while not power_state()["on_ac"] and time.time() < _deadline:
    print("waiting for AC power...", flush=True); time.sleep(30)
POWER = power_state(); print("power:", POWER, flush=True)
torch.set_num_threads(8)

src = RES / "narratives" / "qwen2.5-1.5b_describe_C+T+V_detr_git-base-coco_s0.jsonl"
texts = [json.loads(l)["final"] for l in open(src, encoding="utf-8")][:30]
rows = []
for name in TTS_BACKENDS:
    for device in (["cuda", "cpu"] if name != "sapi5" else ["cpu"]):
        tts = make_tts(name, device=device)
        for t in texts[:3]:
            tts.synthesize(t)
        rtf = []
        for i, t in enumerate(texts):
            if device == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter(); w, sr = tts.synthesize(t, seed=i)
            if device == "cuda": torch.cuda.synchronize()
            rtf.append((time.perf_counter() - t0) / (len(w) / sr))
        rows.append({"tts": name, "device": device, "n": len(texts), "RTF": round(float(np.median(rtf)), 4),
                     "RTF_mean": round(float(np.mean(rtf)), 4), "RTF_std": round(float(np.std(rtf)), 4)})
        print(rows[-1], flush=True)
        del tts; gc.collect(); torch.cuda.empty_cache()
pd.DataFrame(rows).to_csv(RES / "exp4b_tts_rtf.csv", index=False)
save_json({"env": env_info(), "power": POWER, "rows": rows}, "exp4b_tts_rtf.json")
