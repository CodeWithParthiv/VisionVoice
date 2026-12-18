"""Write every results table of the paper as LaTeX straight from the CSV results,
so no number in the paper is typed by hand.  Output: paper/tables/*.tex"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES, OUT = ROOT / "experiments/results", ROOT / "paper/tables"
OUT.mkdir(parents=True, exist_ok=True)


def bold_best(vals, fmt, best="max"):
    v = np.array(vals, dtype=float)
    tgt = np.nanmax(v) if best == "max" else np.nanmin(v)
    return [("\\textbf{" + fmt.format(x) + "}") if np.isclose(x, tgt) else ("--" if np.isnan(x) else fmt.format(x)) for x in v]


def write(name, s):
    (OUT / f"{name}.tex").write_text(s, encoding="utf-8")
    print("wrote", name)


# ------------------------------------------------------------------ Table: captioning
def t_caption():
    d = pd.read_csv(RES / "exp1_captioning.csv")
    lat = pd.read_csv(RES / "exp1b_caption_latency.csv") if (RES / "exp1b_caption_latency.csv").exists() else None
    names = {"blip-base": "BLIP-B$^\\dagger$", "blip-large": "BLIP-L", "git-base-coco": "GIT-B", "vit-gpt2": "ViT-GPT2"}
    m = d[d.model.isin(names)].reset_index(drop=True)
    if lat is not None:
        g = dict(lat[lat.device == "cuda"][["model", "median_ms"]].values)
        c = dict(lat[lat.device == "cpu"][["model", "median_ms"]].values)
        m["gpu"] = m.model.map(g); m["cpu"] = m.model.map(c) / 1000
    else:
        m["gpu"] = m.gpu_ms; m["cpu"] = m.cpu_ms / 1000
    cols = {k: bold_best(m[k], "{:.1f}") for k in ["BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "CLIPScore", "RefCLIPScore"]}
    cols["gpu"] = bold_best(m.gpu, "{:.0f}", "min"); cols["cpu"] = bold_best(m.cpu, "{:.2f}", "min")
    rows = []
    for i, r in m.iterrows():
        rows.append(f"{names[r.model]} & {r.params_M:.0f} & " + " & ".join(cols[k][i] for k in
                    ["BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "CLIPScore", "RefCLIPScore", "gpu", "cpu"]) + r" \\")
    h = d[d.model == "human (ref #1)"].iloc[0]
    rows.append(r"\midrule" + f"\nHuman (ref.~1) & -- & -- & -- & -- & -- & {h.CLIPScore:.1f} & {h.RefCLIPScore:.1f} & -- & -- \\\\")
    write("tab_caption", r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Captioning back-ends on 500 COCO val2017 images. Quality scores $\times 100$. Latency is the median
per image at batch size~1 (GPU: RTX~3050, FP16; CPU: i5-13450HX, FP32, 8 threads). $^\dagger$Back-end of the reference tool.}
\label{tab:caption}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrrrrrrrr}
\toprule
Model & Params (M) & BLEU-4 & METEOR & ROUGE-L & CIDEr & CLIP-S & RefCLIP-S & GPU (ms) & CPU (s) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


# ------------------------------------------------------------------ Table: grounders
def t_ground():
    d = pd.read_csv(RES / "exp2_grounding.csv")
    lab = {"detr": "DETR-R50", "detr-hp": "DETR-R50 (HP)", "clip": "CLIP ViT-L/14", "clip-hp": "CLIP ViT-L/14 (HP)"}
    order = ["detr", "detr-hp", "clip", "clip-hp"]
    rows = []
    for g in order:
        r = d[d.grounder == g].iloc[0]
        rows.append(f"{lab[g]} & {r.tau:.3g} & {r.precision:.1f} & {r.recall:.1f} & {r.F1:.1f} & {r.tags_per_img:.2f} & {r.ms_per_img:.0f} \\\\")
    write("tab_ground", r"""\begin{table}[t]
\centering
\footnotesize
\caption{Object tagging on the 500 evaluation images (80 COCO classes, micro-averaged, \%).
Thresholds were fitted on the separate calibration split. HP = high-precision operating point.}
\label{tab:ground}
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{lrrrrrr}
\toprule
Grounder & $\tau$ & P & R & F1 & tags/img & ms/img \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------ Table: main ablation (Qwen2.5-1.5B)
def _nar():
    d = pd.read_csv(RES / "exp3_narrative.csv")
    if (RES / "exp3_narrative_extra.csv").exists():
        d = pd.concat([d, pd.read_csv(RES / "exp3_narrative_extra.csv")], ignore_index=True)
    d["grounder"] = d.grounder.fillna("-")
    st = pd.read_csv(RES / "exp3c_stats.csv")
    st["grounder"] = st.grounder.replace({"none": "-"})
    orig = st[st.lexicon == "orig"][["llm", "mode", "config", "grounder", "captioner", "seed", "CHAIR_s", "p_vs_C"]]
    orig = orig.rename(columns={"CHAIR_s": "CHAIR_s_orig", "p_vs_C": "p_orig"})
    ours = st[st.lexicon == "ours"][["llm", "mode", "config", "grounder", "captioner", "seed", "p_vs_C"]]
    d = d.merge(orig, on=["llm", "mode", "config", "grounder", "captioner", "seed"], how="left")
    d = d.merge(ours, on=["llm", "mode", "config", "grounder", "captioner", "seed"], how="left")
    return d


def fmt_ms(x):
    x = x.dropna()
    if len(x) > 1:
        return f"{x.mean():.1f}{{\\scriptsize$\\pm${x.std(ddof=1):.1f}}}"
    return f"{x.mean():.1f}"


def stars(p):
    if pd.isna(p):
        return ""
    return "$^{\\ast\\ast}$" if p < 0.001 else ("$^{\\ast}$" if p < 0.05 else "")


def t_ablation():
    d = _nar()
    d = d[(d.llm == "qwen2.5-1.5b") & (d.captioner == "git-base-coco")]
    plan = [("C", "-", "C (reference design)"), ("C+T", "detr", "C+T, DETR"),
            ("C+T+V", "detr", "C+T+V, DETR"), ("C+T+V", "detr-hp", "C+T+V, DETR-HP"),
            ("C+V", "detr-hp", "C+V, DETR-HP"), ("C+V", "clip", "C+V, CLIP")]
    body = []
    for mode in ["story", "describe"]:
        body.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{mode} mode}}}} \\\\")
        for cfg, g, lab in plan:
            x = d[(d["mode"] == mode) & (d.config == cfg) & (d.grounder == g)]
            if x.empty:
                continue
            s0 = x[x.seed == 0].iloc[0]
            n = x.seed.nunique()
            body.append(f"{lab}{'$^{(3)}$' if n == 3 else ''} & {fmt_ms(x.CHAIR_i)} & {fmt_ms(x.CHAIR_s)}{stars(s0.p_vs_C)} & "
                        f"{s0.CHAIR_s_orig:.1f}{stars(s0.p_orig)} & {fmt_ms(x.coverage)} & {fmt_ms(x.CLIPScore)} & "
                        f"{x.regen_rate.mean():.0f} \\\\")
        body.append(r"\midrule")
    body = body[:-1]
    write("tab_ablation", r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Narrative grounding with Qwen2.5-1.5B and GIT-B captions on 500 images (\%). C = caption in prompt,
T = grounder tags in prompt, V = GNV verification. CHAIR$_s^{\mathrm{orig}}$ re-scores the same narratives with the
original CHAIR synonym list~\cite{rohrbach2018chair} instead of our lexicon. $^{(3)}$Mean$\pm$std over seeds 0--2;
other rows seed~0. Exact McNemar test against C (seed 0): $^{\ast}p<0.05$, $^{\ast\ast}p<0.001$.
``Regen'' is the share of narratives regenerated at least once (\%).}
\label{tab:ablation}
\setlength{\tabcolsep}{6pt}
\begin{tabular}{lrrrrrr}
\toprule
Configuration & CHAIR$_i\downarrow$ & CHAIR$_s\downarrow$ & CHAIR$_s^{\mathrm{orig}}\downarrow$ & Coverage$\uparrow$ & CLIP-S$\uparrow$ & Regen \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


# ------------------------------------------------------------------ Table: LLM comparison
def t_llm():
    d = _nar()
    d = d[(d.captioner == "git-base-coco") & (d.seed == 0)]
    llms = [("qwen2.5-0.5b", "Qwen2.5-0.5B"), ("qwen2.5-1.5b", "Qwen2.5-1.5B"), ("smollm2-1.7b", "SmolLM2-1.7B")]
    cfgs = [("C", "-"), ("C+V", "detr-hp"), ("C+T+V", "detr-hp")]
    body = []
    for l, ln in llms:
        first = True
        for cfg, g in cfgs:
            row = []
            for mode in ["story", "describe"]:
                x = d[(d.llm == l) & (d["mode"] == mode) & (d.config == cfg) & (d.grounder == g)]
                if x.empty:
                    row += ["--"] * 3; continue
                r = x.iloc[0]
                row += [f"{r.CHAIR_s:.1f}{stars(r.p_vs_C)}", f"{r.coverage:.1f}", f"{r.words:.0f}"]
            name = f"\\multirow{{3}}{{*}}{{{ln}}}" if first else ""
            first = False
            cl = cfg if g == "-" else f"{cfg}"
            body.append(f"{name} & {cl} & " + " & ".join(row) + r" \\")
        body.append(r"\midrule")
    body = body[:-1]
    write("tab_llm", r"""\begin{table}[t]
\centering
\footnotesize
\caption{Effect of the language model (seed 0, GIT-B captions, DETR-HP grounder). CHAIR$_s$ and coverage in \%, W = mean words.
$^{\ast}p<0.05$, $^{\ast\ast}p<0.001$ vs.\ C for the same model and mode.}
\label{tab:llm}
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{llrrrrrr}
\toprule
 & & \multicolumn{3}{c}{Story} & \multicolumn{3}{c}{Describe} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
LLM & Cfg. & CH$_s\downarrow$ & Cov.$\uparrow$ & W & CH$_s\downarrow$ & Cov.$\uparrow$ & W \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------ Table: TTS
def t_tts():
    d = pd.read_csv(RES / "exp4_tts.csv")
    if (RES / "exp4b_tts_rtf.csv").exists():   # RTF re-measured on AC power supersedes E4's
        r = pd.read_csv(RES / "exp4b_tts_rtf.csv").set_index(["tts", "device"]).RTF
        d["RTF"] = [r.get((t, dv), np.nan) for t, dv in zip(d.tts, d.device)]
    names = {"mms-vits": "MMS-VITS", "speecht5": "SpeechT5", "sapi5": "SAPI5"}
    rows = []
    for t in ["mms-vits", "speecht5", "sapi5"]:
        q = d[(d.tts == t) & d.WER.notna()].iloc[0]
        g = d[(d.tts == t) & (d.device == "cuda")]
        c = d[(d.tts == t) & (d.device == "cpu")]
        rows.append(f"{names[t]} & {q.WER:.1f}{{\\scriptsize$\\pm${q.WER_ci95:.1f}}} & {q.STOI:.3f} & {q.PESQ:.2f} & "
                    f"{(g.RTF.iloc[0] if len(g) else float('nan')):.3f} & {c.RTF.iloc[0]:.3f} \\\\".replace("nan", "--"))
    write("tab_tts", r"""\begin{table}[t]
\centering
\footnotesize
\caption{Offline speech engines on 100 VisionVoice narratives. WER from a Whisper-small round trip
($\pm$ 95\% CI); STOI and PESQ are SQUIM reference-free estimates; RTF = synthesis time / audio length
(median of 30 narratives, on AC power). SAPI5 runs on the CPU only.}
\label{tab:tts}
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{lrrrrr}
\toprule
Engine & WER (\%)$\downarrow$ & STOI$\uparrow$ & PESQ$\uparrow$ & RTF$_{\mathrm{GPU}}$ & RTF$_{\mathrm{CPU}}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------ Table: end-to-end
def t_e2e():
    d = pd.read_csv(RES / "exp5_e2e.csv")
    lab = {"baseline": "Base", "visionvoice": "VV"}
    rows = []
    for dev, dn in [("cuda", "GPU"), ("cpu", "CPU")]:
        for p in ["baseline", "visionvoice"]:
            r = d[(d.device == dev) & (d.pipeline == p)].iloc[0]
            rows.append(f"{dn} & {lab[p]} & {r.caption_s:.2f} & {r.grounding_s:.2f} & {r.llm_s:.2f} & {r.verify_s:.2f} & {r.tts_s:.2f} & "
                        f"\\textbf{{{r.total_s:.2f}}} \\\\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    write("tab_e2e", r"""\begin{table}[t]
\centering
\footnotesize
\caption{Mean end-to-end latency per image in seconds (describe mode, batch size 1; 50 images on GPU, 10 on CPU,
after warm-up). Base: the reference design run locally (BLIP-B, caption-only prompt). VV: VisionVoice (GIT-B, DETR tags
and GNV). Both use Qwen2.5-1.5B and MMS-VITS.}
\label{tab:e2e}
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{llrrrrrr}
\toprule
 & & Caption & Ground & LLM & Verify & TTS & Total \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    for f in [t_caption, t_ground, t_ablation, t_llm, t_tts, t_e2e]:
        try:
            f()
        except (FileNotFoundError, IndexError, KeyError) as e:
            print("skip", f.__name__, type(e).__name__, e)
