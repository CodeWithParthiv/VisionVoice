"""Run the full VisionVoice pipeline on a handful of evaluation photos and save, for each one,
the photo, caption, tags, draft, verified narration, verification report, timings and audio.
Output: demo/samples/<id>/{image.jpg, result.json, narration.wav}  +  demo/samples/index.md
"""
import json, shutil, sys
from pathlib import Path
import soundfile as sf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from visionvoice.pipeline import VisionVoice  # noqa: E402

IDS = [133343, 106281, 131444, 190841, 474039, 568439]
split = {s["image_id"]: s for s in json.load(open(ROOT / "data/eval_split.json"))}
out = ROOT / "demo/samples"; out.mkdir(parents=True, exist_ok=True)
vv = VisionVoice()  # GIT-B, DETR, Qwen2.5-1.5B, MMS-VITS
lines = ["# VisionVoice demo samples", "",
         "Each sample was produced by the full pipeline (GIT-B, DETR-HP verifier, Qwen2.5-1.5B, GNV, MMS-VITS; caption-only prompt, i.e. the C+V configuration).", ""]
for iid in IDS:
    d = out / str(iid); d.mkdir(exist_ok=True)
    src = ROOT / "data/images" / split[iid]["file_name"]
    shutil.copy(src, d / "image.jpg")
    im = Image.open(src).convert("RGB")
    for mode in ("describe", "story"):
        r = vv.run(im, mode=mode, use_tags=False, verify=True, seed=0)
        sf.write(d / f"{mode}.wav", r.audio, r.sr)
        res = {"image_id": iid, "mode": mode, "caption": r.caption, "tags": r.tags, "draft": r.draft,
               "narration": r.narrative, "verification": r.verification,
               "timings_s": {k: round(v, 3) for k, v in r.timings.items()}}
        json.dump(res, open(d / f"{mode}.json", "w"), indent=1)
        lines += [f"## {iid} ({mode})", f"![]({iid}/image.jpg)", "",
                  f"- **Caption:** {r.caption}", f"- **Detected:** {', '.join(r.tags) or 'none'}",
                  f"- **First draft:** {r.draft}",
                  f"- **Flagged by GNV:** {', '.join(r.verification.get('flagged', [])) or 'nothing'}",
                  f"- **Narration:** {r.narrative}", f"- **Audio:** [{mode}.wav]({iid}/{mode}.wav)",
                  f"- **Time:** {r.timings['total']:.2f} s", ""]
        print(iid, mode, r.verification, r.narrative[:90], flush=True)
(out / "index.md").write_text("\n".join(lines), encoding="utf-8")
