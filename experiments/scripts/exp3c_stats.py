"""Experiment 3c - robustness and significance of the narrative results (CPU only).

1. Re-scores every narrative with the ORIGINAL CHAIR synonym list (Rohrbach et al., 2018;
   data/chair/synonyms.txt) instead of our own lexicon. GNV uses our lexicon to detect
   mentions, so this checks that the gains are not an artefact of sharing one word list
   between the method and the metric.
2. 95% bootstrap confidence intervals (2,000 resamples over images) for CHAIR_s.
3. Exact McNemar tests (paired over images) of each configuration vs. the caption-only
   baseline C with the same LLM, mode, captioner and seed.
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
from common import RES, DATA, load_split
from visionvoice.vocab import mentioned_objects

rng = np.random.default_rng(0)

# ---------------------------------------------------------------- original CHAIR lexicon
def plural_forms(w):
    if " " in w:
        head, tail = w.rsplit(" ", 1)
        return {w} | {f"{head} {p}" for p in plural_forms(tail)}
    out = {w, w + "s"}
    if w.endswith(("s", "x", "ch", "sh")):
        out.add(w + "es")
    if w.endswith("y") and len(w) > 2 and w[-2] not in "aeiou":
        out.add(w[:-1] + "ies")
    if w.endswith("f"):
        out.add(w[:-1] + "ves")
    if w.endswith("fe"):
        out.add(w[:-2] + "ves")
    return out


entries = []
for line in open(DATA / "chair/synonyms.txt"):
    words = [w.strip().lower() for w in line.split(",") if w.strip()]
    if not words:
        continue
    for w in set(words):
        for f in plural_forms(w):
            entries.append((f, words[0]))
for irr, cat in [("men", "person"), ("women", "person"), ("people", "person"), ("children", "person"),
                 ("mice", "mouse"), ("knives", "knife"), ("geese", "bird"), ("oxen", "cow"), ("sheep", "sheep")]:
    entries.append((irr, cat))
# compound blockers used by the original implementation (a "hot dog" is not a dog, etc.)
for comp, cat in [("hot dog", "hot dog"), ("teddy bear", "teddy bear"), ("baseball bat", "baseball bat"),
                  ("baseball glove", "baseball glove"), ("tennis racket", "tennis racket"),
                  ("motor bike", "motorcycle"), ("passenger plane", "airplane"), ("fire truck", "truck"),
                  ("toilet seat", "toilet"), ("cell phone", "cell phone"), ("stop sign", "stop sign")]:
    entries.append((comp, cat))
entries.sort(key=lambda e: -len(e[0]))
PATTERNS = [(re.compile(r"\b" + re.escape(s) + r"\b"), c) for s, c in entries]


def mentioned_orig(text):
    t = " " + text.lower() + " "
    found = set()
    for pat, cat in PATTERNS:
        if pat.search(t):
            found.add(cat)
            t = pat.sub(" ", t)
    return found


# ---------------------------------------------------------------- scoring
split = {s["image_id"]: s for s in load_split("eval")}
GT = {"ours": {i: set(s["gt_objects"]) for i, s in split.items()},
      "orig": {i: set(s["objects"]) | set().union(*[mentioned_orig(c) for c in s["captions"]]) for i, s in split.items()}}
MATCH = {"ours": mentioned_objects, "orig": mentioned_orig}


def score_file(path, lex):
    per = {}
    for l in open(path, encoding="utf-8"):
        j = json.loads(l)
        m = MATCH[lex](j["final"]); h = m - GT[lex][j["image_id"]]
        per[j["image_id"]] = (len(m), len(h))
    return per


def summarise(per):
    ids = sorted(per)
    m = np.array([per[i][0] for i in ids]); h = np.array([per[i][1] for i in ids])
    anyh = (h > 0).astype(float)
    boot = [anyh[rng.integers(0, len(ids), len(ids))].mean() for _ in range(2000)]
    return {"CHAIR_i": 100 * h.sum() / max(1, m.sum()), "CHAIR_s": 100 * anyh.mean(),
            "CHAIR_s_lo": 100 * np.percentile(boot, 2.5), "CHAIR_s_hi": 100 * np.percentile(boot, 97.5)}, ids, anyh


def mcnemar(a, b):
    """exact two-sided McNemar on paired binary outcomes"""
    n01 = int(((a == 1) & (b == 0)).sum()); n10 = int(((a == 0) & (b == 1)).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


files = sorted((RES / "narratives").glob("*.jsonl"))
rows, cache = [], {}
for f in files:
    if sum(1 for _ in open(f, encoding="utf-8")) != len(split):
        continue  # leftover from the 32-image sanity run
    llm, mode, cfg, grounder, *rest = f.stem.split("_")
    seed = int(rest[-1][1:]); captioner = "_".join(rest[:-1])
    for lex in ("ours", "orig"):
        s, ids, anyh = summarise(score_file(f, lex))
        cache[(llm, mode, cfg, grounder, captioner, seed, lex)] = anyh
        rows.append({"llm": llm, "mode": mode, "config": cfg, "grounder": grounder, "captioner": captioner,
                     "seed": seed, "lexicon": lex, **{k: round(v, 2) for k, v in s.items()}})
df = pd.DataFrame(rows)

# McNemar vs. caption-only baseline
pv = []
for r in df.itertuples():
    base = cache.get((r.llm, r.mode, "C", "none", r.captioner, r.seed, r.lexicon))
    if r.config == "C" or base is None:
        pv.append((None, None, None)); continue
    pv.append(mcnemar(base, cache[(r.llm, r.mode, r.config, r.grounder, r.captioner, r.seed, r.lexicon)]))
df["fixed_vs_C"], df["new_vs_C"], df["p_vs_C"] = zip(*pv)
df.to_csv(RES / "exp3c_stats.csv", index=False)

show = df[(df.llm == "qwen2.5-1.5b") & (df.captioner == "git-base-coco") & (df.seed == 0)]
print(show.pivot_table(index=["mode", "config", "grounder"], columns="lexicon",
                       values=["CHAIR_s", "p_vs_C"]).round(4).to_string())
