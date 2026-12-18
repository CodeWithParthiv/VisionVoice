"""Image captioning back-ends (all run locally through Hugging Face transformers)."""
from __future__ import annotations
import torch
from PIL import Image
from transformers import (AutoProcessor, BlipForConditionalGeneration, BlipProcessor,
                          AutoModelForCausalLM, VisionEncoderDecoderModel, ViTImageProcessor,
                          AutoTokenizer)

CAPTIONERS = {
    "blip-base": "Salesforce/blip-image-captioning-base",   # baseline used by the reference tool
    "blip-large": "Salesforce/blip-image-captioning-large",
    "git-base-coco": "microsoft/git-base-coco",
    "vit-gpt2": "nlpconnect/vit-gpt2-image-captioning",
}


class Captioner:
    """Loads one captioning model once and keeps it resident (the reference tool
    re-created its pipeline on every request)."""

    def __init__(self, name: str = "blip-large", device: str | None = None, fp16: bool = True):
        self.name = name
        self.repo = CAPTIONERS[name]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if (fp16 and self.device == "cuda") else torch.float32
        if name.startswith("blip"):
            self.proc = BlipProcessor.from_pretrained(self.repo)
            self.model = BlipForConditionalGeneration.from_pretrained(self.repo, torch_dtype=self.dtype)
        elif name.startswith("git"):
            self.proc = AutoProcessor.from_pretrained(self.repo)
            self.model = AutoModelForCausalLM.from_pretrained(self.repo, torch_dtype=self.dtype)
        else:
            self.proc = ViTImageProcessor.from_pretrained(self.repo)
            self.tok = AutoTokenizer.from_pretrained(self.repo)
            self.model = VisionEncoderDecoderModel.from_pretrained(self.repo, torch_dtype=self.dtype)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def caption(self, images, num_beams: int = 3, max_new_tokens: int = 30):
        single = isinstance(images, Image.Image)
        images = [images] if single else images
        images = [im.convert("RGB") for im in images]
        if self.name == "vit-gpt2":
            pix = self.proc(images=images, return_tensors="pt").pixel_values.to(self.device, self.dtype)
            out = self.model.generate(pixel_values=pix, num_beams=num_beams, max_new_tokens=max_new_tokens)
            caps = self.tok.batch_decode(out, skip_special_tokens=True)
        else:
            inp = self.proc(images=images, return_tensors="pt").to(self.device)
            inp["pixel_values"] = inp["pixel_values"].to(self.dtype)
            out = self.model.generate(**inp, num_beams=num_beams, max_new_tokens=max_new_tokens)
            caps = self.proc.batch_decode(out, skip_special_tokens=True)
        caps = [c.strip().removeprefix("arafed ").removeprefix("araffe ").strip() for c in caps]
        return caps[0] if single else caps
