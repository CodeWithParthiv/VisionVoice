"""Local LLM narrator + grounded narrative verification (GNV)."""
from __future__ import annotations
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .vocab import mentioned_objects

LLMS = {
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
}

DEFAULT_WORD_LIMIT = 100     # the app default; the experiments used 50
EXPERIMENT_WORD_LIMIT = 100


def system_prompt(mode, word_limit=DEFAULT_WORD_LIMIT):
    if mode == "story":
        return ("You are a storyteller. Turn the scene you are given into a short, vivid story "
                f"of at most {word_limit} words. Stay faithful to the scene.")
    sentences = "two or three" if word_limit <= 50 else "three to five"
    return ("You describe photos for blind and low-vision listeners. Write " + sentences + " plain "
            f"sentences (at most {word_limit} words) saying what is in the photo and where things are. "
            "Only mention things that are given in the scene information. No speculation.")


def tokens_for(word_limit):
    """Generation budget: about 1.8 tokens per English word (50 words -> 90 tokens)."""
    return int(round(word_limit * 1.8))


def build_prompt(mode, caption, tags=None, avoid=None, word_limit=DEFAULT_WORD_LIMIT):
    msg = f"Scene caption: {caption}\n"
    if tags:
        msg += "Objects detected in the photo: " + ", ".join(tags[:8]) + "\n"
        msg += "Do not introduce objects or animals that are not listed above.\n"
    if avoid:
        msg += "These objects are NOT in the photo, never mention them: " + ", ".join(sorted(avoid)) + "\n"
    msg += "Story:" if mode == "story" else "Description:"
    return [{"role": "system", "content": system_prompt(mode, word_limit)}, {"role": "user", "content": msg}]


def split_sentences(t):
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]


class Narrator:
    def __init__(self, name="qwen2.5-1.5b", device=None):
        self.name, self.repo = name, LLMS[name]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(self.repo, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(self.repo, torch_dtype=dtype).to(self.device).eval()

    @torch.inference_mode()
    def generate(self, chats, max_new_tokens=None, temperature=0.7, top_p=0.9, seed=0):
        max_new_tokens = max_new_tokens or tokens_for(DEFAULT_WORD_LIMIT)
        texts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
        enc = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
        torch.manual_seed(seed)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                                  temperature=temperature, top_p=top_p,
                                  pad_token_id=self.tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        return [self._clean(t) for t in self.tok.batch_decode(gen, skip_special_tokens=True)]

    @staticmethod
    def _clean(t):
        t = t.strip().strip('"').strip()
        t = re.sub(r"^(Story|Description)\s*:\s*", "", t, flags=re.I)
        sents = split_sentences(t)
        # drop a trailing fragment cut by the token limit
        if len(sents) > 1 and not re.search(r"[.!?\"']$", sents[-1]):
            sents = sents[:-1]
        return " ".join(sents)


def verify_and_repair(narrator, mode, captions, tags, narratives, max_retries=2, seed=0,
                      word_limit=DEFAULT_WORD_LIMIT):
    """Grounded Narrative Verification.

    An object mention is *supported* if it appears in the caption or in the grounder's tags.
    Unsupported mentions trigger a constrained regeneration (up to `max_retries`);
    any that survive are removed by dropping the offending sentences.
    Works on a batch; returns repaired narratives and per-item logs.
    """
    n = len(narratives)
    supported = [mentioned_objects(c) | set(t) for c, t in zip(captions, tags)]
    avoid = [set() for _ in range(n)]
    out = list(narratives)
    logs = [{"retries": 0, "pruned": 0, "flagged": []} for _ in range(n)]
    for r in range(max_retries):
        bad = [i for i in range(n) if mentioned_objects(out[i]) - supported[i]]
        if not bad:
            break
        for i in bad:
            u = mentioned_objects(out[i]) - supported[i]
            avoid[i] |= u
            logs[i]["flagged"] = sorted(set(logs[i]["flagged"]) | u)
            logs[i]["retries"] += 1
        chats = [build_prompt(mode, captions[i], tags[i], avoid[i], word_limit=word_limit) for i in bad]
        regen = narrator.generate(chats, max_new_tokens=tokens_for(word_limit), seed=seed + 1000 * (r + 1))
        for i, t in zip(bad, regen):
            out[i] = t
    for i in range(n):
        u = mentioned_objects(out[i]) - supported[i]
        if u:
            sents = split_sentences(out[i])
            keep = [s for s in sents if not (mentioned_objects(s) - supported[i])]
            logs[i]["pruned"] = len(sents) - len(keep)
            logs[i]["flagged"] = sorted(set(logs[i]["flagged"]) | u)
            out[i] = " ".join(keep) if keep else captions[i].capitalize() + "."
    return out, logs
