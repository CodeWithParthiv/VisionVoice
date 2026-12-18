"""Offline text-to-speech back-ends. Each returns (waveform float32 np.ndarray, sample_rate)."""
from __future__ import annotations
import os, re, tempfile, zipfile
import numpy as np
import torch

TTS_BACKENDS = ["mms-vits", "speecht5", "sapi5"]


def _sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


class MMSVits:
    name, sr = "mms-vits", 16000

    def __init__(self, device=None):
        from transformers import VitsModel, AutoTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained("facebook/mms-tts-eng")
        self.model = VitsModel.from_pretrained("facebook/mms-tts-eng").to(self.device).eval()

    @torch.inference_mode()
    def synthesize(self, text, seed=0):
        torch.manual_seed(seed)
        chunks = []
        for s in _sentences(text):
            ids = self.tok(s, return_tensors="pt").to(self.device)
            chunks.append(self.model(**ids).waveform[0].float().cpu().numpy())
            chunks.append(np.zeros(int(0.15 * self.sr), dtype=np.float32))
        return np.concatenate(chunks), self.sr


class SpeechT5:
    name, sr = "speecht5", 16000

    def __init__(self, device=None, speaker="cmu_us_slt_arctic-wav-arctic_a0508.npy"):
        from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
        from huggingface_hub import hf_hub_download
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
        self.model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts").to(self.device).eval()
        self.voc = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(self.device).eval()
        z = hf_hub_download("Matthijs/cmu-arctic-xvectors", "spkrec-xvect.zip", repo_type="dataset")
        with zipfile.ZipFile(z) as zf:
            name = next(n for n in zf.namelist() if n.endswith(speaker))
            with zf.open(name) as f:
                emb = np.load(f)
        self.spk = torch.tensor(emb, dtype=torch.float32).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def synthesize(self, text, seed=0):
        torch.manual_seed(seed)
        chunks = []
        for s in _sentences(text):
            ids = self.proc(text=s, return_tensors="pt")["input_ids"].to(self.device)
            wav = self.model.generate_speech(ids, self.spk, vocoder=self.voc)
            chunks.append(wav.float().cpu().numpy())
            chunks.append(np.zeros(int(0.15 * self.sr), dtype=np.float32))
        return np.concatenate(chunks), self.sr


class Sapi5:
    """Windows SAPI5 voice (Microsoft David), driven directly through COM.
    pyttsx3 2.99 hangs in runAndWait() on this platform, so we talk to SAPI ourselves."""
    name = "sapi5"
    SSFM_CREATE_FOR_WRITE = 3

    def __init__(self, device=None):
        import comtypes.client
        self._client = comtypes.client
        self.voice = comtypes.client.CreateObject("SAPI.SpVoice")

    def synthesize(self, text, seed=0):
        import soundfile as sf
        fd, path = tempfile.mkstemp(suffix=".wav"); os.close(fd)
        stream = self._client.CreateObject("SAPI.SpFileStream")
        stream.Open(path, self.SSFM_CREATE_FOR_WRITE, False)
        self.voice.AudioOutputStream = stream
        self.voice.Speak(text)
        stream.Close()
        wav, sr = sf.read(path, dtype="float32")
        os.remove(path)
        if wav.ndim > 1:
            wav = wav.mean(1)
        return wav, sr


def make_tts(name, device=None):
    return {"mms-vits": MMSVits, "speecht5": SpeechT5, "sapi5": Sapi5}[name](device=device)
