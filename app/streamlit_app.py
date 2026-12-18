"""VisionVoice demo - run with:  streamlit run app/streamlit_app.py"""
import io, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from visionvoice.captioning import CAPTIONERS          # noqa: E402
from visionvoice.narrator import LLMS                  # noqa: E402
from visionvoice.tts import TTS_BACKENDS               # noqa: E402
from visionvoice.vocab import mentioned_objects        # noqa: E402

st.set_page_config(page_title="VisionVoice", page_icon="🔊", layout="wide")


@st.cache_resource(show_spinner="Loading models (first run only)...")
def load_pipeline(captioner, grounder, llm, tts):
    from visionvoice.pipeline import VisionVoice
    return VisionVoice(captioner, grounder, llm, tts)


with st.sidebar:
    st.header("Settings")
    mode = st.radio("Narration mode", ["describe", "story"],
                    format_func=lambda m: {"describe": "Describe (accessibility)", "story": "Story"}[m])
    captioner = st.selectbox("Captioning model", list(CAPTIONERS), index=2)
    grounder = st.selectbox("Grounding back-end", ["detr-hp", "detr", "clip"],
                            help="detr-hp = high-precision threshold (most faithful)")
    llm = st.selectbox("Language model", list(LLMS), index=1)
    tts = st.selectbox("Speech engine", TTS_BACKENDS)
    use_tags = st.checkbox("Add detected objects to prompt", False,
                           help="More complete descriptions, but more risk of mentioning absent objects")
    verify = st.checkbox("Verify narrative against image", True)
    word_limit = st.slider("Maximum words", 30, 150, 100, step=10,
                           help="Upper limit given to the language model. The experiments used 50.")
    st.caption("All models run locally. No API keys, nothing leaves this machine.")

st.title("VisionVoice")
st.write("Upload a photo and VisionVoice will describe it out loud, checking the narration "
         "against the image so it does not mention things that are not there.")

up = st.file_uploader("Image", type=["jpg", "jpeg", "png", "webp"])
if up:
    image = Image.open(up).convert("RGB")
    c1, c2 = st.columns([1, 1.2])
    c1.image(image, use_container_width=True)
    pipe = load_pipeline(captioner, grounder, llm, tts)
    with c2:
        with st.status("Running pipeline...", expanded=False) as s:
            r = pipe.run(image, mode=mode, use_tags=use_tags, verify=verify, seed=int(time.time()) % 1000,
                         word_limit=word_limit)
            s.update(label="Done", state="complete")
        buf = io.BytesIO(); sf.write(buf, r.audio, r.sr, format="WAV")
        st.subheader("Narration")
        st.write(r.narrative)
        st.audio(buf.getvalue(), format="audio/wav")
        st.download_button("Download audio", buf.getvalue(), "visionvoice.wav", "audio/wav")
        with st.expander("Pipeline details", expanded=True):
            st.markdown(f"**Caption:** {r.caption}")
            st.markdown("**Detected objects:** " + (", ".join(r.tags) if r.tags else "_none_"))
            if verify:
                v = r.verification
                if v.get("flagged"):
                    st.warning(f"Draft mentioned unsupported objects: {', '.join(v['flagged'])}. "
                               f"Regenerated {v['retries']}x, pruned {v['pruned']} sentence(s).")
                    st.markdown(f"**First draft:** ~~{r.draft}~~")
                else:
                    st.success("All mentioned objects are supported by the image.")
            st.markdown("**Objects in narration:** " + (", ".join(sorted(mentioned_objects(r.narrative))) or "_none_"))
        t = r.timings
        cols = st.columns(6)
        for col, k in zip(cols, ["caption", "grounding", "llm", "verify", "tts", "total"]):
            col.metric(k.capitalize(), f"{t[k]:.2f}s")
else:
    st.info("Upload a JPG or PNG image to begin.")
