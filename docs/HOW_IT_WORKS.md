# How VisionVoice works: a beginner's guide

This guide explains the project from zero. You don't need to know machine learning to follow it,
only a little Python.

---

## 1. The big picture

VisionVoice is a chain of **five small AI models**. Each one does one job and passes its result to
the next:

```
 photo ──► [1 Captioner] ──► "a man wearing a tie and sunglasses"
   │
   └─────► [2 Detector]  ──► ["person", "tie"]
                                   │
            caption ───────────────┤
                                   ▼
                          [3 Language model] ──► draft text
                                   │
                                   ▼
                          [4 Fact-checker (GNV)] ──► checked text
                                   │
                                   ▼
                          [5 Text-to-speech] ──► audio you can hear
```

All models are downloaded once from [Hugging Face](https://huggingface.co) (a website that hosts
free AI models) and then run on your own computer.

---

## 2. Words you will see

| Term | Simple meaning |
|---|---|
| **Model** | A trained AI program. You give it input (a photo, some text) and it gives output. |
| **Caption** | One short sentence describing a photo. |
| **Object detector** | A model that finds things in a photo (people, cars, dogs…) and says how sure it is about each one. |
| **Confidence / score** | A number from 0 to 1: how sure the model is. 0.95 = very sure. |
| **Threshold (τ, "tau")** | The minimum confidence we accept. If the detector is less sure than this, we ignore that object. |
| **Precision** | Of the objects the detector reported, how many were really there. High precision = few false alarms. |
| **Language model (LLM)** | A model that writes text, like a small offline ChatGPT. |
| **Prompt** | The instructions and information we give the language model. |
| **Token** | A piece of a word. Language models read and write tokens; one English word is about 1.3–1.8 tokens. |
| **Hallucination** | When an AI states something that isn't true, e.g. mentions a chair that isn't in the photo. |
| **GNV** | *Grounded Narrative Verification*: this project's fact-checker. "Grounded" = checked against what is really in the image. |
| **TTS** | *Text-to-speech*: turns text into spoken audio. |
| **Seed** | A number that controls randomness. Same seed = same output, which makes experiments repeatable. |
| **GPU / CUDA** | A graphics card. AI models run 5–10× faster on an NVIDIA GPU. CUDA is NVIDIA's software for this. |
| **FP16 / FP32** | How precisely numbers are stored. FP16 uses half the memory and is faster on a GPU. |
| **COCO** | A famous public dataset of everyday photos, each with 5 human-written captions and labelled objects (80 types). |
| **CHAIR** | A standard way to measure object hallucination: the share of texts that mention an object not in the photo. |

---

## 3. The code, file by file

All the app code lives in `app/`. Read the files in this order.

### `app/streamlit_app.py`: the web page

[Streamlit](https://streamlit.io) turns a Python script into a web page. This file:

- draws the sidebar (mode, models, voice, word limit),
- lets you upload a photo,
- calls the pipeline,
- shows the text, an audio player and the fact-check report.

`@st.cache_resource` keeps the models in memory, so they load only once, not on every click.

### `app/visionvoice/pipeline.py`: the conductor

The `VisionVoice` class loads the four models once (`__init__`) and its `run()` method calls the
five steps in order, timing each one. It returns a `Result` with the caption, objects, draft, final
text, fact-check log, audio and timings.

```python
from visionvoice.pipeline import VisionVoice
from PIL import Image

vv = VisionVoice()                                   # loads the default models
r = vv.run(Image.open("photo.jpg"), mode="describe")
print(r.caption, r.tags, r.narrative)
```

### `app/visionvoice/captioning.py`: step 1, photo to caption

`CAPTIONERS` lists four captioning models. The `Captioner` class loads one of them and its
`caption(image)` method returns a sentence. The default, **GIT-base**, scored best in our tests.

### `app/visionvoice/grounding.py`: step 2, photo to list of objects

Two options:

- **`DetrGrounder`** (default). DETR is an object detector. It returns boxes with a label and a
  confidence. We keep, for each of the 80 COCO object types, the highest confidence, and report the
  object if that is above the threshold.
- **`ClipGrounder`**. CLIP compares the photo with sentences like *"a photo of a dog"* and scores
  how well they match. A per-object correction (`bias`) makes scores comparable between objects.

The thresholds are stored in `grounder_calibration.json`. They were **learned** from 300 separate
photos (experiment E2), not guessed:

- `tau`: best balance between missing objects and false alarms.
- `tau_hp` ("high precision"): stricter. Used by `detr-hp`. At least 90% of reported objects are
  really there. The fact-checker uses this, because a wrong "it's there" would let a hallucination through.

### `app/visionvoice/narrator.py`: steps 3 and 4, writing and fact-checking

**Writing (step 3)**

- `system_prompt()` tells the model its role: a storyteller, or someone describing photos for blind
  listeners.
- `build_prompt()` builds the message: the caption, optionally the detected objects, and (during a
  rewrite) a list of objects that are **not** in the photo.
- `Narrator.generate()` runs the language model and cleans the output (removes quotes, removes a
  half-finished last sentence).

**Fact-checking (step 4): `verify_and_repair()`**

This is the heart of the project. In plain steps:

1. **Supported objects** = objects named in the caption + objects the detector found.
2. Find every object word in the draft (using `vocab.py`).
3. Any object in the draft that is **not** supported is flagged.
4. If something was flagged, ask the model to write again, adding:
   *"These objects are NOT in the photo, never mention them: bench, chair"*. Try up to 2 times.
5. If a flagged object is **still** there, delete each sentence that contains it.
6. If no sentence is left, fall back to the caption itself.

It also records what happened (`flagged`, `retries`, `pruned`) so the app can show it.

### `app/visionvoice/vocab.py`: recognising object words

People write "man", "woman", "kids", "crowd" when the object type is `person`, or "puppy" for `dog`.
`SYNONYMS` maps each of the 80 COCO object types to its common word forms (600+ in total).
`mentioned_objects(text)` returns the set of object types a text mentions, e.g.

```python
mentioned_objects("Two kids sit on a bench")   # {"person", "bench"}
```

It handles plurals and multi-word names ("traffic light", "hot dog").

### `app/visionvoice/tts.py`: step 5, text to speech

Three voices:

- **MMS-VITS** (default): small and fast.
- **SpeechT5 + HiFi-GAN**: more natural, a little slower.
- **SAPI5**: the built-in Windows voice (Windows only).

Each one returns the audio as a list of numbers (a waveform) plus its sample rate.

---

## 4. Tests: `tests/test_vocab_and_verifier.py`

Automatic checks that the object-word matching and the fact-checker behave correctly. They use a
fake language model, so no download is needed:

```bash
python -m pytest tests -q
```

---

## 5. Experiments: `experiments/`

The scripts measure how good each part is, on 500 COCO photos
(a fixed random sample, seed 42):

| Experiment | Question |
|---|---|
| E1 | Which captioner writes the best captions? |
| E2 | How accurate is each detector, and what threshold should it use? |
| E3 | Does GNV reduce hallucination, and does it work with other language models? |
| E4 | Which voice is clearest and most natural? |
| E5 | How long does each step take, on GPU and on CPU? |

Every result is saved in `experiments/results/` as CSV (open it in Excel) or JSON.
`make_figures.py` turns them into the charts in `figures/`.

---

## 6. Ideas to extend it (good first projects)

- Check **numbers** too ("three dogs" when the detector found two).
- Add another language: MMS-TTS has voices for 1,000+ languages.
- Add a "read again slower" button in the app.
- Try a newer, larger language model and see if GNV is still needed.
