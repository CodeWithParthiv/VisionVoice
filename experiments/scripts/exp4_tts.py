"""Experiment 4 - offline TTS back-ends on 100 generated narratives.

Intelligibility: Whisper-small ASR round-trip WER / CER (Whisper English normaliser)
Quality:         TorchAudio SQUIM-objective reference-free STOI, PESQ, SI-SDR estimates
Speed:           real-time factor (synthesis time / audio duration) on GPU and CPU
"""
import json, time, gc
import numpy as np, pandas as pd, torch, torchaudio, soundfile as sf, jiwer, whisper
from whisper.normalizers import EnglishTextNormalizer
from common import RES, ROOT, save_json
from visionvoice.tts import make_tts, TTS_BACKENDS

N = 100
src = RES / "narratives" / "qwen2.5-1.5b_describe_C+T+V_detr_git-base-coco_s0.jsonl"
texts = [json.loads(l)["final"] for l in open(src, encoding="utf-8")][:N]
norm = EnglishTextNormalizer()
asr = whisper.load_model("small", device="cuda")
squim = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().cuda().eval()
audio_dir = ROOT / "demo" / "audio" / "tts_eval"
audio_dir.mkdir(parents=True, exist_ok=True)


def to16k(w, sr):
    w = torch.tensor(w, dtype=torch.float32)
    return torchaudio.functional.resample(w, sr, 16000) if sr != 16000 else w


rows, per = [], []
for name in TTS_BACKENDS:
    for device in (["cuda", "cpu"] if name != "sapi5" else ["cpu"]):
        tts = make_tts(name, device=device)
        tts.synthesize("Warm up sentence.")
        n = N if device == "cuda" or name == "sapi5" else 20
        rtf, wers, cers, stoi, pesq, sisdr, durs = [], [], [], [], [], [], []
        for i, t in enumerate(texts[:n]):
            if device == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter(); w, sr = tts.synthesize(t, seed=i)
            if device == "cuda": torch.cuda.synchronize()
            el = time.perf_counter() - t0
            dur = len(w) / sr; durs.append(dur); rtf.append(el / dur)
            if device == "cpu" and name != "sapi5":
                continue  # CPU pass only measures speed
            sf.write(audio_dir / f"{name}_{i:03d}.wav", w, sr)
            w16 = to16k(w, sr)
            hyp = asr.transcribe(w16.numpy(), language="en", fp16=True, temperature=0)["text"]
            r, h = norm(t), norm(hyp)
            wers.append(jiwer.wer(r, h)); cers.append(jiwer.cer(r, h))
            with torch.inference_mode():
                s, p, d = squim(w16.unsqueeze(0).cuda())
            stoi.append(float(s)); pesq.append(float(p)); sisdr.append(float(d))
            per.append({"tts": name, "i": i, "text": t, "asr": hyp, "wer": wers[-1]})
        row = {"tts": name, "device": device, "n": n, "RTF": round(np.mean(rtf), 3),
               "RTF_std": round(np.std(rtf), 3), "audio_s": round(np.mean(durs), 2)}
        if wers:
            row.update({"WER": round(100 * np.mean(wers), 2), "CER": round(100 * np.mean(cers), 2),
                        "STOI": round(np.mean(stoi), 3), "PESQ": round(np.mean(pesq), 2),
                        "SI-SDR": round(np.mean(sisdr), 2),
                        "WER_ci95": round(196 * np.std(wers) / np.sqrt(len(wers)), 2)})
        print(row, flush=True); rows.append(row)
        del tts; gc.collect(); torch.cuda.empty_cache()

pd.DataFrame(rows).to_csv(RES / "exp4_tts.csv", index=False)
pd.DataFrame(per).to_csv(RES / "exp4_tts_per_item.csv", index=False)
save_json(rows, "exp4_tts.json")
