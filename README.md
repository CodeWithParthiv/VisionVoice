# VisionVoice 🔊

**Turn any photo into a short spoken description, fully offline, without the AI making things up.**

[![Live demo](https://img.shields.io/badge/Live_demo-Hugging_Face-yellow)](https://huggingface.co/spaces/parthiv404/VisionVoice)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-ee4c2c)
![Transformers](https://img.shields.io/badge/🤗_Transformers-4.46-orange)
![License](https://img.shields.io/badge/License-MIT-green)

👉 **Live demo:** https://huggingface.co/spaces/parthiv404/VisionVoice: listen to real outputs, no install needed.

![VisionVoice app: a photo, its spoken narration, and the verification report](demo/screenshots/02_describe_133343.png)

---

## In one minute

You give VisionVoice a photo. It:

1. **Looks** at the photo and writes a one-line caption ("a man wearing a tie and sunglasses").
2. **Finds the objects** that are really in the photo with an object detector (`person`, `tie`).
3. **Writes** a short description (or a short story) with a small AI language model.
4. **Fact-checks** that text: if it mentions an object the detector did not find, it is rewritten or cut.
5. **Reads it aloud** with a text-to-speech voice.

Everything runs **on your own computer**: no internet, no API keys, no photos uploaded anywhere.

### Why the fact-check matters

Language models "hallucinate": they confidently mention things that are not there. For a blind
person listening to a photo description, "a man sitting at a desk" when there is no desk is a real
problem. VisionVoice's main idea, **Grounded Narrative Verification (GNV)**, catches these mistakes
before they are spoken.

**Real example from this project** (`demo/samples/131444`):

| | Text |
|---|---|
| First draft from the AI | "The man in the suit and tie is sitting on a wooden **bench**…" |
| Detector found | `person`, `tie` (no bench) |
| GNV | flagged *bench, book, chair*, asked the model to rewrite twice, then cut the unsupported sentences |
| Spoken result | "A man in a suit and tie is wearing a hat." |

### Results at a glance

Tested on **500 photos** from the COCO dataset:

| What we measured | Without GNV | **With GNV** |
|---|---|---|
| Descriptions that mention an object **not** in the photo | 18.1% | **6.7%** |
| Stories that mention an object **not** in the photo | 16.7% | **4.5%** |

- The drop is statistically significant (p < 0.001, McNemar test) and holds for three different language models.
- **2.4 seconds** per spoken description on a laptop GPU (RTX 3050), all models together in **3.9 GB** of GPU memory.
- Also runs on CPU only (about 16 s per photo).

---

## How it works

![Architecture diagram](diagrams/architecture.png)

| Step | What it does | Model used (default) | Code |
|---|---|---|---|
| 1. Caption | Writes one sentence about the photo | GIT-base (`microsoft/git-base-coco`) | [`captioning.py`](app/visionvoice/captioning.py) |
| 2. Detect | Lists which of 80 everyday objects are in the photo | DETR (`facebook/detr-resnet-50`) | [`grounding.py`](app/visionvoice/grounding.py) |
| 3. Narrate | Writes a description or story from the caption | Qwen2.5-1.5B-Instruct | [`narrator.py`](app/visionvoice/narrator.py) |
| 4. Verify (GNV) | Finds objects in the text that the detector did not see, regenerates or removes them | rule-based, uses a list of 600+ object words | [`narrator.py`](app/visionvoice/narrator.py), [`vocab.py`](app/visionvoice/vocab.py) |
| 5. Speak | Turns the final text into audio | MMS-VITS (`facebook/mms-tts-eng`) | [`tts.py`](app/visionvoice/tts.py) |

[`pipeline.py`](app/visionvoice/pipeline.py) connects the five steps, and
[`streamlit_app.py`](app/streamlit_app.py) is the web page you click on.

📘 **New to this?** [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) explains every file and every
term (caption, token, hallucination, threshold…) in plain language.

### How GNV works (the core idea)

```
draft text ──► find object words in it ("bench", "chair")
                     │
                     ▼
     is every object in the caption or in the detector's list?
          │ yes                                │ no
          ▼                                    ▼
       speak it              ask the model to rewrite, telling it
                             "these objects are NOT in the photo" (up to 2 times)
                                               │ still wrong?
                                               ▼
                             delete the sentences that mention them
```

The detector uses a **high-precision** setting (`detr-hp`): it only reports an object when it is
very sure (90%+ precision on a separate 300-photo calibration set), so the fact-checker trusts it.

### What changed compared with the original idea

The project started from a public "Image-to-Speech GenAI Tool" (BLIP → GPT-3.5 → online voice) and changes it like this:

| | Original tool | VisionVoice |
|---|---|---|
| Where it runs | two cloud APIs (OpenAI + Hugging Face) | fully on your machine, GPU or CPU |
| Language model | GPT-3.5 (paid API key) | Qwen2.5-1.5B / 0.5B, SmolLM2-1.7B (free, local) |
| Captioner | BLIP-base, reloaded on every request | GIT-base (most accurate of 4 tested), loaded once |
| Fact-checking | none | **Grounded Narrative Verification** with DETR or CLIP |
| Modes | story only | story + *describe* (for blind and low-vision listeners) |
| Voice | online VITS endpoint (no longer works) | MMS-VITS, SpeechT5 + HiFi-GAN or Windows SAPI5, all offline |

---

## Run it yourself (step by step)

### What you need

- **Python 3.12** ([download](https://www.python.org/downloads/)). When installing on Windows, tick *"Add Python to PATH"*.
- **Git** ([download](https://git-scm.com/downloads)).
- **About 10 GB of free disk space** for the AI models.
- **A NVIDIA GPU is optional.** Without one it still works, just slower (about 16 s per photo).

### 1. Download the code

```bash
git clone https://github.com/CodeWithParthiv/VisionVoice.git
cd VisionVoice
```

### 2. Create a virtual environment

A virtual environment is a private folder for this project's Python packages, so they don't clash with other projects.

```bash
python -m venv .venv
```

Then **activate** it (you need to do this every time you open a new terminal):

| System | Command |
|---|---|
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| Windows (Command Prompt) | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

You should now see `(.venv)` at the start of your terminal line.

> On Windows, if PowerShell says *"running scripts is disabled"*, run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.

### 3. Install PyTorch

Pick **one** line:

```bash
# NVIDIA GPU (CUDA 12.4)
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# No NVIDIA GPU (CPU only, also for Mac)
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
```

### 4. Install the other packages

```bash
pip install -r requirements.txt
```

### 5. Start the app

```bash
python -m streamlit run app/streamlit_app.py
```

Your browser opens at **http://localhost:8501**. Upload a photo and choose *Describe* or *Story*.

The **first photo takes a few minutes** because the models (~4 GB for the defaults) are downloaded
once. After that it is fast and works without internet.

> Optional: download **every** model used in the experiments up front (~10 GB):
> `python experiments/scripts/download_models.py`

### 6. Run the tests (optional)

```bash
python -m pytest tests -q
```

The tests check the object-word matching and the fact-checker. They need no models and finish in a few seconds.

### App settings (left sidebar)

| Setting | What it does |
|---|---|
| Narration mode | *Describe*: plain, factual, for blind/low-vision listeners. *Story*: a short creative story. |
| Captioning model | GIT-base (default, most accurate), BLIP-base, BLIP-large, ViT-GPT2 |
| Grounding back-end | `detr-hp` (default, strictest), `detr`, or `clip` |
| Language model | Qwen2.5-0.5B (fastest), Qwen2.5-1.5B (default), SmolLM2-1.7B |
| Speech engine | MMS-VITS (default, fast), SpeechT5 (most natural), SAPI5 (Windows voice) |
| Add detected objects to prompt | Gives the model the detector's list; more complete, but more risk of mistakes |
| Verify narrative against image | Turns GNV on/off, so you can see the difference |
| Maximum words | Length limit for the text (30-150, default 100) |

---

## Project structure

```
VisionVoice/
├── app/                          ← the software
│   ├── streamlit_app.py          ← the web page (start here)
│   └── visionvoice/
│       ├── pipeline.py           ← runs the 5 steps in order and times each one
│       ├── captioning.py         ← step 1: photo → caption
│       ├── grounding.py          ← step 2: photo → list of objects (DETR or CLIP)
│       ├── grounder_calibration.json  ← detector confidence thresholds learned from data
│       ├── narrator.py           ← step 3 + 4: writes the text, then fact-checks it (GNV)
│       ├── vocab.py              ← the 80 object types and their 600+ word forms
│       └── tts.py                ← step 5: text → speech
├── tests/                        ← automatic checks (no models needed)
├── experiments/
│   ├── scripts/                  ← one script per experiment (E1–E5) + chart/table makers
│   ├── results/                  ← every result as CSV/JSON, incl. all generated texts
│   ├── logs/                     ← output of every run
│   └── run_all.sh                ← runs all experiments in order
├── data/                         ← which COCO photos were used (photo files not included)
├── demo/
│   ├── screenshots/              ← pictures of the app
│   ├── samples/                  ← 6 photos run through the pipeline, with audio
│   └── audio/engine_comparison/  ← the same text read by all three voices
├── diagrams/                     ← architecture, sequence and GNV diagrams
├── figures/                      ← result charts
├── docs/HOW_IT_WORKS.md          ← beginner's guide to the code
└── requirements.txt              ← Python packages
```

---

## Detailed results

All numbers come from `experiments/results/` and can be regenerated (see below).

**1. Which captioner?** GIT-base is the most accurate (CIDEr 142.8 vs 115.2 for the original
tool's BLIP-base; CLIPScore 77.6, about the same as a human-written caption at 77.4), but also the
slowest (0.48 s per photo on GPU, 6.1 s on CPU).

**2. Does GNV reduce hallucination?** CHAIR<sub>s</sub> = share of texts that mention at least one
object not in the photo (lower is better). Qwen2.5-1.5B, average of 3 random seeds.

| Configuration | Story | Describe | Objects covered (story / describe) |
|---|---|---|---|
| Caption only (original design) | 16.7% | 18.1% | 45.5% / 58.2% |
| + detector objects in prompt | 27.8% | 34.6% | 56.2% / 76.7% |
| + detector objects + GNV | 10.3% | 18.9% | 55.5% / 74.1% |
| **GNV only (default)** | **4.5%** | **6.7%** | 47.5% / 59.5% |

![Hallucination by configuration](figures/fig_ablation_chair.png)

Interesting finding: simply **telling the model which objects are present makes hallucination
worse** (16.7% → 27.8%): it mentions more objects, including wrong ones. Checking the output afterwards works much better.

- With an independent word list (the original CHAIR list) the reduction is still about half (15.8% → 8.0% and 19.4% → 10.2%), p < 0.001.
- GNV also works for other models: Qwen2.5-0.5B (30.4% → 6.6% on stories), SmolLM2-1.7B (14.2% → 5.6%).

**3. Which voice?** SpeechT5 sounds the most natural (estimated PESQ 4.06, word error rate 1.0%);
MMS-VITS is 6× faster but mispronounces rare words (WER 7.3%); the Windows voice is easiest to
understand (WER 0.9%) but sounds the least natural.

**4. How fast?** 2.4 s per spoken description on an RTX 3050 laptop GPU (95% of photos under 3.8 s), 16.0 s on CPU only.

![Time spent in each step](figures/fig_latency.png)

### Hardware used

Intel Core i5-13450HX, 16 GB RAM, NVIDIA RTX 3050 Laptop GPU (6 GB), Windows 11, Python 3.12,
PyTorch 2.6 + CUDA 12.4.

---

## Reproduce the experiments

This is only needed if you want to re-run the measurements; the app works without it.

1. Download the COCO 2017 annotations (~250 MB):
   http://images.cocodataset.org/annotations/annotations_trainval2017.zip
   and unzip it into `data/`, so you get `data/annotations/captions_val2017.json` and `data/annotations/instances_val2017.json`.
2. Download the photos and build the splits (same photos every time, fixed random seed):
   ```bash
   python experiments/scripts/prepare_data.py     # 500 evaluation photos
   python experiments/scripts/prepare_calib.py    # 300 separate calibration photos
   ```
3. Run the experiments (needs Git Bash on Windows; the full run takes many hours):
   ```bash
   bash experiments/run_all.sh e1 e2 e3 e3x e3c e4 e4b e5 e1b figs
   ```

| Stage | Script | Question it answers |
|---|---|---|
| E1 / E1b | `exp1_captioning.py`, `exp1b_caption_latency.py` | Which captioner is best? (BLEU, METEOR, ROUGE-L, CIDEr, CLIPScore, speed) |
| E2 | `exp2_grounding.py` | How accurate are DETR and CLIP at listing objects? Sets their thresholds. |
| E3 / E3x | `exp3_narrative.py` | Does GNV reduce hallucination? Compares every combination. |
| E3c | `exp3c_stats.py` | Is the result robust? Second word list, confidence intervals, significance tests. |
| E4 / E4b | `exp4_tts.py`, `exp4b_tts_rtf.py` | Which voice is clearest (Whisper word error rate), most natural (SQUIM), fastest? |
| E5 | `exp5_e2e.py` | End-to-end time per step, memory use, GPU vs CPU. |

The experiments use a 50-word limit (the app defaults to 100) so the numbers above stay reproducible.

---

## What failed and what I changed

Every item below is backed by a file in this repo, so you can check it.

**1. The original tool stopped working.** The starting point (BLIP → GPT-3.5 → online VITS) depended on
two cloud APIs. The voice endpoint no longer responded, and GPT-3.5 needed a paid key.
*Change:* moved every stage to local models (GIT-base, Qwen2.5, MMS-VITS/SpeechT5), so it runs offline on a laptop.

**2. Giving the model more facts made it hallucinate more.** My first idea was to put the detector's
object list into the prompt. That raised hallucination from 16.7% to 27.8% on stories and from 18.1% to
34.6% on descriptions: the model started naming more objects, including wrong ones.
Combining the list with the checker (10.3% / 18.9%) was still worse than the checker alone.
*Change:* dropped the list from the default prompt and check the output afterwards instead (GNV only: 4.5% / 6.7%).
Evidence: `experiments/results/exp3_narrative.csv`, `figures/fig_ablation_chair.png`.

**3. CLIP was not reliable enough to act as the fact-checker.** At its best-F1 threshold CLIP had only
54.9% precision; forcing high precision (80.0%) cut recall to 26.3%. A checker that is wrong half the time
lets hallucinations through or deletes true sentences.
*Change:* switched the default to DETR and picked its threshold for ≥ 90% target precision on a separate
300-photo calibration split, so the test photos never tuned it (89.4% precision, 78.1% recall on the test set).
Evidence: `experiments/results/exp2_grounding.csv`, `app/visionvoice/grounder_calibration.json`.

**4. Asking the model to rewrite was not always enough.** Out of 500 descriptions, GNV flagged 83;
rewriting fixed 70, but 13 still named a missing object after two tries (stories: 76 flagged, 8 left).
*Change:* added a last step that deletes the sentences that still mention unsupported objects
(see `demo/samples/131444`). Evidence: the `log` field in `experiments/results/narratives/*.jsonl`.

**5. My hallucination score could have been grading its own homework.** GNV and the metric used the same
object word list, so a drop might only mean "GNV agrees with itself".
*Change:* re-scored everything with the original, independent CHAIR word list. The reduction holds
(15.8% → 8.0% stories, 19.4% → 10.2% descriptions, p < 0.001). Evidence: `experiments/results/exp3c_stats.csv`.

**6. Timing numbers changed depending on whether the laptop was plugged in.** On battery the GPU clocks
down, which makes latency numbers unreliable.
*Change:* wrote `experiments/scripts/power_state.py`; timing experiments wait for AC power and save the
power and GPU state next to every result.

**7. Smaller engineering failures along the way** (all visible in `experiments/logs/`):
- The captioning experiment crashed at the end with `TypeError: Object of type float32 is not JSON serializable`
  while saving results. Fixed in `common.py` by converting NumPy values before saving.
- Model downloads failed on Windows with `WinError 1314` (no symlink permission) and dropped connections;
  COCO photo downloads hit DNS errors. Added retry with back-off to both download scripts.
- MMS-VITS is 6× faster than SpeechT5 but mispronounces rare words (7.3% vs 1.0% word error rate).
  I kept it as the default for speed and left SpeechT5 one click away in the sidebar.
- A free CPU server needs 15+ seconds per photo, so the live demo plays recorded outputs instead of running the models live.

---

## Limitations

- GNV checks **objects only** (80 COCO types). It does not check counts, colours, actions or positions.
- The captioners were trained on COCO, so their scores on COCO photos are optimistic.
- The *describe* mode is designed for blind and low-vision listeners but has **not yet been tested with them**.
- On a free CPU server one photo takes 15+ seconds, which is why the live demo shows recorded examples.

## Built with

[PyTorch](https://pytorch.org) · [Hugging Face Transformers](https://huggingface.co/docs/transformers) ·
[Streamlit](https://streamlit.io) · [OpenCLIP](https://github.com/mlfoundations/open_clip) ·
[COCO dataset](https://cocodataset.org) · object word lists adapted from CHAIR (Rohrbach et al., EMNLP 2018)

## License

[MIT](LICENSE): free to use, copy and change, as long as the copyright notice is kept.
