"""Visual grounding back-ends used for (1) object tags that enrich the LLM prompt and
(2) post-hoc verification of the generated narrative.

Two interchangeable back-ends:
  * ClipGrounder  - open-vocabulary, zero-shot (OpenCLIP ViT-L/14), class-bias corrected
  * DetrGrounder  - closed-set COCO detector (DETR-ResNet-50)
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .vocab import SYNONYMS

COCO_CATS = list(SYNONYMS.keys())
_PROMPTS = ["a photo of a {}.", "a photo containing a {}.", "a {} in the scene.", "a close-up photo of a {}."]
CALIB_FILE = Path(__file__).with_name("grounder_calibration.json")


def _load_calib():
    return json.load(open(CALIB_FILE)) if CALIB_FILE.exists() else {}


class ClipGrounder:
    name = "clip"

    def __init__(self, arch="ViT-L-14-quickgelu", pretrained="openai", device=None):
        import open_clip
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        self.model = self.model.to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()
        self.tok = open_clip.get_tokenizer(arch)
        with torch.inference_mode():
            embs = []
            for c in COCO_CATS:
                t = self.tok([p.format(c) for p in _PROMPTS]).to(self.device)
                e = self.model.encode_text(t).float()
                e = e / e.norm(dim=-1, keepdim=True)
                e = e.mean(0)
                embs.append(e / e.norm())
            self.text = torch.stack(embs)                       # [80, d]
        cal = _load_calib().get("clip", {})
        self.bias = np.array(cal.get("bias", [0.0] * len(COCO_CATS)), dtype=np.float32)
        self.tau = cal.get("tau", 0.03)

    @torch.inference_mode()
    def raw_scores(self, images):
        ims = torch.stack([self.preprocess(im.convert("RGB")) for im in images]).to(self.device)
        if self.device == "cuda":
            ims = ims.half()
        f = self.model.encode_image(ims).float()
        f = f / f.norm(dim=-1, keepdim=True)
        return (f @ self.text.T).cpu().numpy()                  # [B, 80] cosine similarities

    def scores(self, images):
        return self.raw_scores(images) - self.bias              # class-bias corrected

    def tags(self, images, tau=None):
        tau = self.tau if tau is None else tau
        s = self.scores(images)
        return [[COCO_CATS[j] for j in np.argsort(-row) if row[j] > tau] for row in s]


class DetrGrounder:
    name = "detr"

    def __init__(self, repo="facebook/detr-resnet-50", device=None):
        from transformers import DetrForObjectDetection, DetrImageProcessor
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = DetrImageProcessor.from_pretrained(repo, revision="no_timm")
        self.model = DetrForObjectDetection.from_pretrained(repo, revision="no_timm").to(self.device).eval()
        self.id2label = self.model.config.id2label
        self.tau = _load_calib().get("detr", {}).get("tau", 0.7)

    @torch.inference_mode()
    def scores(self, images):
        """Max detection confidence per COCO category, shape [B, 80]."""
        images = [im.convert("RGB") for im in images]
        inp = self.proc(images=images, return_tensors="pt").to(self.device)
        out = self.model(**inp)
        probs = out.logits.softmax(-1)[..., :-1]                # drop no-object
        res = np.zeros((len(images), len(COCO_CATS)), dtype=np.float32)
        conf, lab = probs.max(-1)
        conf, lab = conf.cpu().numpy(), lab.cpu().numpy()
        for b in range(len(images)):
            for c, l in zip(conf[b], lab[b]):
                name = self.id2label.get(int(l))
                if name in COCO_CATS:
                    j = COCO_CATS.index(name)
                    res[b, j] = max(res[b, j], c)
        return res

    def tags(self, images, tau=None):
        tau = self.tau if tau is None else tau
        s = self.scores(images)
        return [[COCO_CATS[j] for j in np.argsort(-row) if row[j] > tau] for row in s]


def make_grounder(name: str):
    """'detr' / 'clip' use the F1-optimal threshold; a '-hp' suffix selects the
    high-precision threshold (calibration precision >= 0.90)."""
    base = name.removesuffix("-hp")
    g = {"clip": ClipGrounder, "detr": DetrGrounder}[base]()
    if name.endswith("-hp"):
        g.tau = _load_calib().get(base, {}).get("tau_hp", g.tau)
        g.name = name
    return g
