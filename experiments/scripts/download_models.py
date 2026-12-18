"""Pre-fetch every model used in the project into the local Hugging Face cache."""
import time
from huggingface_hub import snapshot_download, hf_hub_download, list_repo_files

REPOS = [
    "Salesforce/blip-image-captioning-base", "Salesforce/blip-image-captioning-large",
    "microsoft/git-base-coco", "nlpconnect/vit-gpt2-image-captioning",
    "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "facebook/mms-tts-eng", "microsoft/speecht5_tts", "microsoft/speecht5_hifigan",
]
for r in REPOS:
    for attempt in range(40):
        try:
            files = list_repo_files(r)
            ign = ["*.msgpack", "*.h5", "*.onnx", "*.ot", "onnx/*", "*.gguf", "*.tflite", "*.pth"]
            if any(f.endswith(".safetensors") for f in files):
                ign.append("*.bin")          # avoid downloading the same weights twice
            snapshot_download(r, ignore_patterns=ign)
            print("ok", r, flush=True); break
        except Exception as e:
            print("retry", r, str(e)[:120], flush=True); time.sleep(min(60, 5 * (attempt + 1)))
snapshot_download("facebook/detr-resnet-50", revision="no_timm")
hf_hub_download("Matthijs/cmu-arctic-xvectors", "spkrec-xvect.zip", repo_type="dataset")
import open_clip
open_clip.create_model_and_transforms("ViT-L-14-quickgelu", pretrained="openai")
open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
import whisper
whisper.load_model("small", device="cpu")
print("ALL DONE")
