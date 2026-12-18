"""Generate every result figure (PDF for the paper, PNG for slides/README) from experiments/results."""
import json, textwrap
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RES, FIG = ROOT / "experiments/results", ROOT / "figures"
PFIG = ROOT / "paper/figures"
FIG.mkdir(exist_ok=True); PFIG.mkdir(parents=True, exist_ok=True)

# validated categorical palette (fixed order), recessive ink for text/axes
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
    "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42,
    "mathtext.fontset": "stix",
})
COL_W, PAGE_W = 3.45, 7.1


def save(fig, name):
    fig.savefig(PFIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.03, dpi=220)
    plt.close(fig)


def bars(ax, x, h, color, w, label=None, err=None):
    b = ax.bar(x, h, w, color=color, label=label, edgecolor="white", linewidth=0.8,
               yerr=err, error_kw=dict(ecolor=INK2, elinewidth=0.7, capsize=1.5))
    return b


# ---------------------------------------------------------------- F1 caption quality vs latency
def fig_caption_tradeoff():
    d = pd.read_csv(RES / "exp1_captioning.csv")
    d = d[d.model != "human (ref #1)"].copy()
    lat_f = RES / "exp1b_caption_latency.csv"
    if lat_f.exists():  # clean re-timing supersedes the E1 timings
        lat = pd.read_csv(lat_f)
        for dev, col in [("cuda", "gpu_ms"), ("cpu", "cpu_ms")]:
            m = dict(lat[lat.device == dev][["model", "median_ms"]].values)
            d[col] = d.model.map(m)
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.75))
    names = {"blip-base": "BLIP-B", "blip-large": "BLIP-L", "git-base-coco": "GIT-B", "vit-gpt2": "ViT-GPT2"}
    for ax, col, lab in [(axs[0], "gpu_ms", "GPU latency (ms/img)"), (axs[1], "cpu_ms", "CPU latency (ms/img)")]:
        for i, r in enumerate(d.itertuples()):
            ax.scatter(getattr(r, col), r.CIDEr, s=26, color=C[0], edgecolor="white", linewidth=1, zorder=3)
            ax.annotate(names[r.model], (getattr(r, col), r.CIDEr), xytext=(4, -3 if i % 2 else 3),
                        textcoords="offset points", fontsize=6.6, color=INK)
        ax.set_xlabel(lab); ax.grid(axis="both")
        ax.margins(x=0.28, y=0.15)
    axs[0].set_ylabel("CIDEr")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_caption_tradeoff")


# ---------------------------------------------------------------- F2 grounder calibration curves
def fig_grounder():
    j = json.load(open(RES / "exp2_grounding.json"))
    rows = {r["grounder"]: r for r in j["rows"]}
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.6), sharey=True)
    for ax, g, title, xl in [(axs[0], "detr", "DETR-R50", r"confidence threshold $\tau$"),
                             (axs[1], "clip", "CLIP ViT-L/14 (bias-corrected)", r"score threshold $\tau$")]:
        c = j["curves"][g]
        x = np.array(c["grid"])
        p, r = np.array(c["ev_p"]) * 100, np.array(c["ev_r"]) * 100
        f = 2 * p * r / np.maximum(p + r, 1e-9)
        ax.plot(x, p, color=C[0], lw=1.6, label="precision")
        ax.plot(x, r, color=C[1], lw=1.6, label="recall")
        ax.plot(x, f, color=C[2], lw=1.6, label="F1")
        ax.axvline(rows[g]["tau"], color=INK2, lw=0.8, ls="--")
        ax.set_title(title); ax.set_xlabel(xl)
    axs[0].set_ylabel("tagging score (%)"); axs[0].set_ylim(0, 100)
    axs[0].legend(loc="lower left", handlelength=1.2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_grounder_curves")


# ---------------------------------------------------------------- F3 ablation (CHAIR) for Qwen2.5-1.5B
CFG_ORDER = [("C", "-"), ("C+T", "detr-hp"), ("C+T+V", "detr-hp"), ("C+V", "detr-hp")]
CFG_LABEL = {("C", "-"): "C (reference)", ("C+T", "detr-hp"): "C+T", ("C+T+V", "detr-hp"): "C+T+V",
             ("C+V", "detr-hp"): "C+V"}


def fig_ablation():
    d = pd.read_csv(RES / "exp3_narrative.csv")
    d = d[(d.llm == "qwen2.5-1.5b") & (d.captioner == "git-base-coco") & (d.seed == 0)]
    fig, axs = plt.subplots(2, 1, figsize=(COL_W, 3.0), sharex=True)
    x = np.arange(len(CFG_ORDER)); w = 0.38
    for ax, metric, lab in [(axs[0], "CHAIR_s", r"CHAIR$_s$ (%) $\downarrow$"), (axs[1], "coverage", r"object coverage (%) $\uparrow$")]:
        for k, (mode, col) in enumerate([("story", C[0]), ("describe", C[1])]):
            vals = [d[(d["mode"] == mode) & (d.config == c) & (d.grounder == g)][metric].values[0] for c, g in CFG_ORDER]
            bars(ax, x + (k - 0.5) * w, vals, col, w, label=mode)
            for xi, v in zip(x + (k - 0.5) * w, vals):
                ax.text(xi, v + 0.4, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="bottom", fontsize=5.6, color=INK2)
        ax.set_ylabel(lab)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    axs[0].legend(ncol=2, loc="upper right")
    axs[1].set_xticks(x); axs[1].set_xticklabels([CFG_LABEL[k] for k in CFG_ORDER], fontsize=6.4)
    fig.tight_layout(h_pad=0.4)
    save(fig, "fig_ablation_chair")


# ---------------------------------------------------------------- F4 LLM comparison
def fig_llms():
    d = pd.read_csv(RES / "exp3_narrative.csv")
    d = d[(d.captioner == "git-base-coco") & (d.seed == 0)]
    llms = [("qwen2.5-0.5b", "Qwen2.5-0.5B"), ("qwen2.5-1.5b", "Qwen2.5-1.5B"), ("smollm2-1.7b", "SmolLM2-1.7B")]
    cfgs = [("C", "-", "C (caption only)"), ("C+T", "detr", "C+T"), ("C+T+V", "detr", "C+T+V (GNV)")]
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.85), sharey=True)
    w = 0.26; x = np.arange(len(llms))
    for ax, mode in zip(axs, ["story", "describe"]):
        for k, (c, g, lab) in enumerate(cfgs):
            vals = [d[(d.llm == l) & (d["mode"] == mode) & (d.config == c) & (d.grounder == g)].CHAIR_s.values[0] for l, _ in llms]
            bars(ax, x + (k - 1) * w, vals, C[k], w, label=lab)
        ax.set_xticks(x); ax.set_xticklabels([n.replace("-", "-\n", 1) for _, n in llms], fontsize=6.4)
        ax.set_title(f"{mode} mode")
    axs[0].set_ylabel(r"CHAIR$_s$ (%) $\downarrow$")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=0.5, rect=(0, 0, 1, 0.92))
    save(fig, "fig_llm_chair")


# ---------------------------------------------------------------- F5 most hallucinated objects before / after
def fig_top_hallucinated():
    def counts(path):
        cnt = {}
        for l in open(path, encoding="utf-8"):
            for o in json.loads(l)["hallucinated"]:
                cnt[o] = cnt.get(o, 0) + 1
        return cnt
    base = counts(RES / "narratives/qwen2.5-1.5b_story_C_none_git-base-coco_s0.jsonl")
    full = counts(RES / "narratives/qwen2.5-1.5b_story_C+V_detr-hp_git-base-coco_s0.jsonl")
    top = sorted(base, key=lambda k: -base[k])[:10][::-1]
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    y = np.arange(len(top)); h = 0.38
    ax.barh(y + h / 2, [base[t] for t in top], h, color=C[0], label="C (caption only)", edgecolor="white", linewidth=0.8)
    ax.barh(y - h / 2, [full.get(t, 0) for t in top], h, color=C[2], label="C+V (GNV, DETR-HP)", edgecolor="white", linewidth=0.8)
    ax.set_yticks(y); ax.set_yticklabels(top)
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("narratives mentioning the absent object (of 500)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "fig_top_hallucinated")


# ---------------------------------------------------------------- F6 TTS
def fig_tts():
    d = pd.read_csv(RES / "exp4_tts.csv")
    if (RES / "exp4b_tts_rtf.csv").exists():   # AC-power re-timing supersedes E4's RTF
        r = pd.read_csv(RES / "exp4b_tts_rtf.csv").set_index(["tts", "device"]).RTF
        d["RTF"] = [r.get((t, dv), np.nan) for t, dv in zip(d.tts, d.device)]
    names = {"mms-vits": "MMS-VITS", "speecht5": "SpeechT5", "sapi5": "SAPI5"}
    q = d[d.WER.notna()].copy()
    fig, axs = plt.subplots(1, 3, figsize=(COL_W, 1.55))
    xs = np.arange(len(q))
    bars(axs[0], xs, q.WER, C[0], 0.6, err=q.WER_ci95)
    axs[0].set_ylabel(r"ASR WER (%) $\downarrow$")
    bars(axs[1], xs, q.STOI, C[0], 0.6); axs[1].set_ylabel(r"est. STOI $\uparrow$"); axs[1].set_ylim(0.8, 1.0)
    # RTF: GPU and CPU
    tts_order = list(q.tts)
    for k, (dev, col) in enumerate([("cuda", C[0]), ("cpu", C[1])]):
        vals = [d[(d.tts == t) & (d.device == dev)].RTF.values[0] if len(d[(d.tts == t) & (d.device == dev)]) else np.nan for t in tts_order]
        bars(axs[2], xs + (k - 0.5) * 0.36, vals, col, 0.36, label="GPU" if dev == "cuda" else "CPU")
    axs[2].set_ylabel(r"real-time factor $\downarrow$"); axs[2].legend(loc="upper left", handlelength=1)
    for ax in axs:
        ax.set_xticks(xs); ax.set_xticklabels([names[t] for t in q.tts], rotation=35, ha="right", fontsize=6.4)
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_tts")


# ---------------------------------------------------------------- F7 end-to-end latency breakdown
def fig_latency():
    d = pd.read_csv(RES / "exp5_e2e.csv")
    stages = [("caption_s", "caption"), ("grounding_s", "grounding"), ("llm_s", "LLM"), ("verify_s", "verify"), ("tts_s", "TTS")]
    fig, axs = plt.subplots(2, 1, figsize=(COL_W, 1.9))
    for ax, dev in zip(axs, ["cuda", "cpu"]):
        sub = d[d.device == dev]
        labels = {"baseline": "baseline", "visionvoice": "VisionVoice"}
        for i, r in enumerate(sub.itertuples()):
            left = 0
            for k, (col, lab) in enumerate(stages):
                v = getattr(r, col)
                ax.barh(i, v, 0.6, left=left, color=C[k], edgecolor="white", linewidth=1,
                        label=lab if i == 0 else None)
                left += v
            ax.text(left, i, f"  {left:.2f} s", va="center", fontsize=6.6, color=INK)
        ax.set_yticks(range(len(sub))); ax.set_yticklabels([labels[p] for p in sub.pipeline])
        ax.set_title("GPU (RTX 3050 6 GB, FP16)" if dev == "cuda" else "CPU only (FP32)", loc="left", fontsize=7.5)
        ax.grid(axis="x"); ax.grid(axis="y", visible=False)
        ax.set_xlim(0, sub.total_s.max() * 1.22)
    axs[1].set_xlabel("mean seconds per image")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(h_pad=0.3, rect=(0, 0.1, 1, 1))
    fig.legend(h, l, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.02), handlelength=1, columnspacing=0.8)
    save(fig, "fig_latency")


# ---------------------------------------------------------------- F8 qualitative examples
def fig_qualitative(ids=(133343, 106281, 131444)):
    split = {s["image_id"]: s for s in json.load(open(ROOT / "data/eval_split.json"))}
    base = {json.loads(l)["image_id"]: json.loads(l) for l in open(RES / "narratives/qwen2.5-1.5b_describe_C_none_git-base-coco_s0.jsonl", encoding="utf-8")}
    full = {json.loads(l)["image_id"]: json.loads(l) for l in open(RES / "narratives/qwen2.5-1.5b_describe_C+V_detr-hp_git-base-coco_s0.jsonl", encoding="utf-8")}
    caps = dict(pd.read_csv(RES / "captions_git-base-coco.csv")[["image_id", "caption"]].values)
    if ids is None:  # pick examples where baseline hallucinated and GNV fixed it, with short texts
        cand = [i for i in base if base[i]["hallucinated"] and not full[i]["hallucinated"]
                and len(base[i]["final"].split()) < 42 and len(full[i]["final"].split()) < 40]
        ids = cand[:3]
    fig, axs = plt.subplots(len(ids), 2, figsize=(PAGE_W, 0.86 * len(ids)), gridspec_kw={"width_ratios": [1, 6.2]})
    for row, iid in zip(axs, ids):
        im = Image.open(ROOT / "data/images" / split[iid]["file_name"]).convert("RGB")
        row[0].imshow(im); row[0].axis("off")
        row[1].axis("off")
        hall = set(base[iid]["hallucinated"])
        txt = (f"$\\bf{{Caption}}$ (GIT-B): {caps[iid]}\n"
               f"$\\bf{{Without\\ GNV}}$: " + "\n".join(textwrap.wrap(base[iid]["final"], 135)) +
               f"\n      unsupported objects: {', '.join(sorted(hall))}\n"
               f"$\\bf{{With\\ GNV}}$: " + "\n".join(textwrap.wrap(full[iid]["final"], 135)))
        row[1].text(0, 0.5, txt, va="center", ha="left", fontsize=6.9, color=INK, linespacing=1.3)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0, wspace=0.03, hspace=0.12)
    save(fig, "fig_qualitative")
    return ids


if __name__ == "__main__":
    import sys
    todo = sys.argv[1:] or ["caption_tradeoff", "grounder", "ablation", "llms", "top_hallucinated", "tts", "latency", "qualitative"]
    for t in todo:
        try:
            globals()[f"fig_{t}"](); print("ok", t)
        except FileNotFoundError as e:
            print("skip", t, e.filename)
