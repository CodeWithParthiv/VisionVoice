"""End-to-end VisionVoice pipeline: image -> caption -> tags -> narrative -> verify -> speech."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
import torch
from .captioning import Captioner
from .grounding import make_grounder
from .narrator import Narrator, build_prompt, verify_and_repair, tokens_for, DEFAULT_WORD_LIMIT
from .tts import make_tts


@dataclass
class Result:
    caption: str = ""
    tags: list = field(default_factory=list)
    draft: str = ""
    narrative: str = ""
    verification: dict = field(default_factory=dict)
    audio: object = None
    sr: int = 16000
    timings: dict = field(default_factory=dict)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class VisionVoice:
    def __init__(self, captioner="git-base-coco", grounder="detr-hp", llm="qwen2.5-1.5b", tts="mms-vits"):
        self.captioner = Captioner(captioner)
        self.grounder = make_grounder(grounder) if grounder else None
        self.narrator = Narrator(llm)
        self.tts = make_tts(tts)

    def run(self, image, mode="describe", use_tags=True, verify=True, seed=0, word_limit=DEFAULT_WORD_LIMIT):
        r, t = Result(), {}
        t0 = time.perf_counter()
        r.caption = self.captioner.caption(image); _sync()
        t["caption"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        r.tags = self.grounder.tags([image])[0] if (self.grounder and (use_tags or verify)) else []
        _sync(); t["grounding"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        prompt = build_prompt(mode, r.caption, r.tags if use_tags else None, word_limit=word_limit)
        r.draft = self.narrator.generate([prompt], max_new_tokens=tokens_for(word_limit), seed=seed)[0]
        _sync(); t["llm"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        if verify and self.grounder:
            out, logs = verify_and_repair(self.narrator, mode, [r.caption], [r.tags], [r.draft], seed=seed,
                                          word_limit=word_limit)
            r.narrative, r.verification = out[0], logs[0]
        else:
            r.narrative = r.draft
        _sync(); t["verify"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        r.audio, r.sr = self.tts.synthesize(r.narrative, seed=seed)
        _sync(); t["tts"] = time.perf_counter() - t0
        t["total"] = sum(t.values())
        r.timings = t
        return r
