"""Experiment 2 - grounder calibration (on the disjoint 300-image calibration split) and
object-tagging accuracy on the 500-image evaluation split.

CLIP: per-class bias = mean cosine over calibration images; global threshold tau chosen to
maximise micro-F1 on calibration. DETR: tau chosen the same way.
"""
import json, time
import numpy as np, pandas as pd, torch
from common import load_split, load_images, batched, save_json, RES, ROOT
from visionvoice.grounding import ClipGrounder, DetrGrounder, COCO_CATS, CALIB_FILE

cal, ev = load_split("calib"), load_split("eval")
cal_im, ev_im = load_images(cal), load_images(ev)


def onehot(split):
    # tagging ground truth = COCO instance labels only (what a detector can be expected to see)
    y = np.zeros((len(split), len(COCO_CATS)), dtype=bool)
    for i, s in enumerate(split):
        for o in s["objects"]:
            y[i, COCO_CATS.index(o)] = True
    return y


def prf(pred, y):
    tp = (pred & y).sum(); fp = (pred & ~y).sum(); fn = (~pred & y).sum()
    p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
    return p, r, 2 * p * r / max(1e-9, p + r)


def all_scores(g, ims, bs):
    out = []
    for b in batched(ims, bs):
        out.append(g.raw_scores(b) if isinstance(g, ClipGrounder) else g.scores(b))
    return np.concatenate(out)


y_cal, y_ev = onehot(cal), onehot(ev)
calib, rows, curves = {}, [], {}
for G in (ClipGrounder, DetrGrounder):
    g = G()
    s_cal = all_scores(g, cal_im, 32 if G is ClipGrounder else 1)
    if G is ClipGrounder:
        bias = s_cal.mean(0)
        s_cal = s_cal - bias
        grid = np.round(np.arange(-0.02, 0.08, 0.0025), 4)
    else:
        bias = None
        grid = np.round(np.arange(0.3, 0.99, 0.02), 3)
    f1s = [prf(s_cal > t, y_cal)[2] for t in grid]
    tau = float(grid[int(np.argmax(f1s))])
    # high-precision operating point: lowest threshold with calibration precision >= 0.90
    hp = [t for t in grid if prf(s_cal > t, y_cal)[0] >= 0.90]
    tau_hp = float(hp[0]) if hp else float(grid[-1])
    calib[g.name] = {"tau": tau, "tau_hp": tau_hp, **({"bias": bias.tolist()} if bias is not None else {})}
    # evaluation split
    torch.cuda.synchronize(); t0 = time.perf_counter()
    s_ev = all_scores(g, ev_im, 1)
    torch.cuda.synchronize(); ms = (time.perf_counter() - t0) / len(ev_im) * 1000
    if bias is not None:
        s_ev = s_ev - bias
    p, r, f = prf(s_ev > tau, y_ev)
    curves[g.name] = {"grid": grid.tolist(), "cal_f1": f1s,
                      "ev_p": [float(prf(s_ev > t, y_ev)[0]) for t in grid],
                      "ev_r": [float(prf(s_ev > t, y_ev)[1]) for t in grid]}
    php, rhp, fhp = prf(s_ev > tau_hp, y_ev)
    rows.append({"grounder": g.name + "-hp", "tau": tau_hp, "precision": round(php * 100, 1),
                 "recall": round(rhp * 100, 1), "F1": round(fhp * 100, 1),
                 "tags_per_img": round((s_ev > tau_hp).sum(1).mean(), 2), "ms_per_img": round(ms, 1)})
    rows.append({"grounder": g.name, "tau": tau, "precision": round(p * 100, 1), "recall": round(r * 100, 1),
                 "F1": round(f * 100, 1), "tags_per_img": round((s_ev > tau).sum(1).mean(), 2),
                 "ms_per_img": round(ms, 1)})
    np.save(RES / f"grounder_scores_{g.name}.npy", s_ev)
    print(rows[-1], flush=True)
    del g; torch.cuda.empty_cache()

json.dump(calib, open(CALIB_FILE, "w"))
pd.DataFrame(rows).to_csv(RES / "exp2_grounding.csv", index=False)
save_json({"rows": rows, "curves": curves, "gt_objects_per_img": float(y_ev.sum(1).mean())}, "exp2_grounding.json")
