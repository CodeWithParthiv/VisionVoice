"""Experiment 3 - narrative generation: object hallucination and grounding.

Configurations (C = caption in prompt, T = grounder tags in prompt, V = verification/repair):
  C        caption-only prompt (what the reference tool does, with a local LLM)
  C+T      caption + tags
  C+V      caption-only prompt, but verified against caption+tags
  C+T+V    full VisionVoice
Metrics: CHAIR_i, CHAIR_s, object coverage, CLIPScore, words, <=50-word compliance,
         distinct-2, regeneration rate, pruning rate, gen time per item.
"""
import argparse, json, time, gc
import numpy as np, pandas as pd, torch
from common import load_split, load_images, save_json, RES, ClipScorer, batched
from visionvoice.narrator import Narrator, build_prompt, verify_and_repair, tokens_for, EXPERIMENT_WORD_LIMIT as WL
from visionvoice.vocab import chair
from visionvoice.grounding import COCO_CATS

ap = argparse.ArgumentParser()
ap.add_argument("--captioner", default="git-base-coco")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--extra", action="store_true", help="only the extra seed runs for the GNV configs")
args = ap.parse_args()

split = load_split("eval")
if args.quick:
    split = split[:32]
images = load_images(split)
calib = json.load(open(RES.parent.parent / "app/visionvoice/grounder_calibration.json"))
TAGS = {}
for g in ("clip", "detr"):
    s = np.load(RES / f"grounder_scores_{g}.npy")[:len(split)]
    for suffix, key in (("", "tau"), ("-hp", "tau_hp")):
        TAGS[g + suffix] = [[COCO_CATS[j] for j in np.argsort(-row) if row[j] > calib[g][key]] for row in s]


def captions_for(name):
    df = pd.read_csv(RES / f"captions_{name}.csv")
    m = dict(zip(df.image_id, df.caption))
    return [m[s["image_id"]] for s in split]


scorer = ClipScorer()
img_feats = scorer.img(images)


def distinct2(texts):
    bi = [tuple(t.lower().split()[i:i + 2]) for t in texts for i in range(len(t.split()) - 1)]
    return len(set(bi)) / max(1, len(bi))


def run(narr, mode, cfg, grounder, caps, seed, tag_name):
    use_t, use_v = "T" in cfg, "V" in cfg
    tags = TAGS[grounder] if grounder else [[] for _ in split]
    t0 = time.perf_counter()
    drafts = []
    for b in batched(list(range(len(split))), 16):
        chats = [build_prompt(mode, caps[i], tags[i] if use_t else None, word_limit=WL) for i in b]
        drafts += narr.generate(chats, max_new_tokens=tokens_for(WL), seed=seed)
    torch.cuda.synchronize(); t_gen = time.perf_counter() - t0
    logs = [{"retries": 0, "pruned": 0, "flagged": []} for _ in split]
    final = drafts
    if use_v:
        final, logs = [], []
        for b in batched(list(range(len(split))), 16):
            o, l = verify_and_repair(narr, mode, [caps[i] for i in b], [tags[i] for i in b],
                                     [drafts[i] for i in b], seed=seed, word_limit=WL)
            final += o; logs += l
    torch.cuda.synchronize(); t_all = time.perf_counter() - t0
    ch = [chair(t, s["gt_objects"]) for t, s in zip(final, split)]
    words = np.array([len(t.split()) for t in final])
    cs = scorer.clipscore(img_feats, final)
    row = {"llm": narr.name, "mode": mode, "config": cfg, "grounder": grounder or "-", "captioner": tag_name,
           "seed": seed,
           "CHAIR_i": round(100 * sum(c["n_hall"] for c in ch) / max(1, sum(c["n_mentioned"] for c in ch)), 2),
           "CHAIR_s": round(100 * np.mean([c["any_hall"] for c in ch]), 2),
           "coverage": round(100 * np.mean([c["coverage"] for c in ch]), 2),
           "objs_per_text": round(np.mean([c["n_mentioned"] for c in ch]), 2),
           "CLIPScore": round(100 * cs.mean(), 2),
           "words": round(words.mean(), 1), "le50": round(100 * (words <= 50).mean(), 1),
           "distinct2": round(100 * distinct2(final), 1),
           "regen_rate": round(100 * np.mean([l["retries"] > 0 for l in logs]), 1),
           "prune_rate": round(100 * np.mean([l["pruned"] > 0 for l in logs]), 1),
           "s_per_item": round(t_all / len(split), 3), "s_per_item_gen_only": round(t_gen / len(split), 3)}
    print(row, flush=True)
    key = f"{narr.name}_{mode}_{cfg}_{grounder or 'none'}_{tag_name}_s{seed}"
    with open(RES / "narratives" / f"{key}.jsonl", "w", encoding="utf-8") as f:
        for s, d, t, c, l in zip(split, drafts, final, ch, logs):
            f.write(json.dumps({"image_id": s["image_id"], "draft": d, "final": t,
                                "hallucinated": c["hallucinated"], "log": l}) + "\n")
    return row


(RES / "narratives").mkdir(exist_ok=True)
caps_main = captions_for(args.captioner)
if args.extra:
    rows = []
    # (a) seeds 1-2 for the two GNV configs with the default LLM
    # (b) the same two configs (seed 0) for the other two LLMs
    jobs = [("qwen2.5-1.5b", s) for s in (1, 2)] + [("qwen2.5-0.5b", 0), ("smollm2-1.7b", 0)]
    current = None
    for llm, seed in jobs:
        if llm != current:
            if current is not None:
                del narr; gc.collect(); torch.cuda.empty_cache()
            narr, current = Narrator(llm), llm
        for mode in ["story", "describe"]:
            for cfg in ("C+V", "C+T+V"):
                rows.append(run(narr, mode, cfg, "detr-hp", caps_main, seed, args.captioner))
                pd.DataFrame(rows).to_csv(RES / "exp3_narrative_extra.csv", index=False)
    raise SystemExit
rows = []
out_csv = RES / ("exp3_narrative_quick.csv" if args.quick else "exp3_narrative.csv")
for llm in ["qwen2.5-1.5b", "qwen2.5-0.5b", "smollm2-1.7b"]:
    narr = Narrator(llm)
    for mode in ["story", "describe"]:
        plan = [("C", None), ("C+T", "detr"), ("C+T+V", "detr")]
        if llm == "qwen2.5-1.5b":
            plan += [("C+V", "detr"), ("C+T", "detr-hp"), ("C+T+V", "detr-hp"), ("C+V", "detr-hp"),
                     ("C+T", "clip"), ("C+T+V", "clip"), ("C+V", "clip")]
        for cfg, g in plan:
            rows.append(run(narr, mode, cfg, g, caps_main, 0, args.captioner))
            pd.DataFrame(rows).to_csv(out_csv, index=False)
        if llm == "qwen2.5-1.5b":
            for seed in (1, 2):   # seed variance for the headline comparison
                for cfg, g in [("C", None), ("C+T+V", "detr")]:
                    rows.append(run(narr, mode, cfg, g, caps_main, seed, args.captioner))
            # reference-tool setting: BLIP-base caption, caption-only prompt
            rows.append(run(narr, mode, "C", None, captions_for("blip-base"), 0, "blip-base"))
            rows.append(run(narr, mode, "C+T+V", "detr", captions_for("blip-base"), 0, "blip-base"))
            pd.DataFrame(rows).to_csv(out_csv, index=False)
    del narr; gc.collect(); torch.cuda.empty_cache()
pd.DataFrame(rows).to_csv(out_csv, index=False)
