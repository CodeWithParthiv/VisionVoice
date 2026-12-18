"""Shared helpers for all experiments."""
import json, sys, time, platform
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
DATA, RES, LOGS = ROOT / "data", ROOT / "experiments" / "results", ROOT / "experiments" / "logs"
RES.mkdir(parents=True, exist_ok=True)

from visionvoice.vocab import mentioned_objects  # noqa: E402


def load_split(name="eval"):
    split = json.load(open(DATA / f"{name}_split.json"))
    folder = DATA / ("images" if name == "eval" else "calib_images")
    for s in split:
        s["path"] = str(folder / s["file_name"])
        # CHAIR ground truth: instance labels  U  objects named in the five human captions
        s["gt_objects"] = sorted(set(s["objects"]) | set().union(*[mentioned_objects(c) for c in s["captions"]]))
    return split


def load_images(split):
    return [Image.open(s["path"]).convert("RGB") for s in split]


def batched(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def env_info():
    return {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu": platform.processor(), "os": platform.platform(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def save_json(obj, name):
    json.dump(obj, open(RES / name, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


class ClipScorer:
    """CLIPScore / RefCLIPScore (Hessel et al., EMNLP 2021) with OpenAI ViT-B/32."""

    def __init__(self, device="cuda"):
        import open_clip
        self.device = device
        self.model, _, self.pre = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
        self.model = self.model.to(device).eval()
        self.tok = open_clip.get_tokenizer("ViT-B-32-quickgelu")

    @torch.inference_mode()
    def img(self, images, bs=64):
        out = []
        for b in batched(images, bs):
            f = self.model.encode_image(torch.stack([self.pre(i) for i in b]).to(self.device)).float()
            out.append(f / f.norm(dim=-1, keepdim=True))
        return torch.cat(out)

    @torch.inference_mode()
    def txt(self, texts, prefix="A photo depicts ", bs=256):
        out = []
        for b in batched(texts, bs):
            f = self.model.encode_text(self.tok([prefix + t for t in b]).to(self.device)).float()
            out.append(f / f.norm(dim=-1, keepdim=True))
        return torch.cat(out)

    def clipscore(self, img_feats, texts):
        t = self.txt(texts)
        return (2.5 * torch.clamp((img_feats * t).sum(-1), min=0)).cpu().numpy()

    def refclipscore(self, img_feats, texts, refs):
        cs = self.clipscore(img_feats, texts)
        t = self.txt(texts)
        out = []
        for i, rs in enumerate(refs):
            r = self.txt(rs)
            m = max(float((r @ t[i]).max()), 0.0)
            out.append(2 * cs[i] * m / (cs[i] + m) if cs[i] + m > 0 else 0.0)
        return cs, np.array(out)


def coco_metrics(preds: dict, refs: dict):
    """BLEU-1..4, METEOR, ROUGE-L, CIDEr via pycocoevalcap. preds: id->str, refs: id->[str]."""
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.cider.cider import Cider
    tok = PTBTokenizer()
    gts = tok.tokenize({k: [{"caption": c} for c in v] for k, v in refs.items()})
    res = tok.tokenize({k: [{"caption": preds[k]}] for k in refs})
    out = {}
    b, _ = Bleu(4).compute_score(gts, res)
    out.update({f"BLEU-{i+1}": b[i] for i in range(4)})
    try:
        out["METEOR"], _ = Meteor().compute_score(gts, res)
    except Exception as e:  # METEOR needs Java; record failure rather than crash
        print("METEOR failed:", e); out["METEOR"] = float("nan")
    out["ROUGE-L"], _ = Rouge().compute_score(gts, res)
    out["CIDEr"], _ = Cider().compute_score(gts, res)
    return out
