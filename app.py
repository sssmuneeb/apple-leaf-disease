import streamlit as st
from fastai.vision.all import *
import torch

# If you used custom functions when building your DataLoaders in the notebook
# (for example get_x, get_y or a custom label function), copy them here,
# ABOVE load_learner, otherwise loading export.pkl will fail.


@st.cache_resource
def load_model():
    try:
        return load_learner("export.pkl", cpu=True)
    except UnboundLocalError:
        # fastai hid the real error, so load directly to reveal it
        torch.load("export.pkl", map_location="cpu", weights_only=False)
        raise


learn = load_model()

st.title("Apple Leaf Disease Detector")
st.write("Upload a photo of an apple leaf and the model will predict its condition.")

file = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])

if file is not None:
    img = PILImage.create(file)
    st.image(img.to_thumb(320), caption="Uploaded image")

    with st.spinner("Analysing..."):
        pred, idx, probs = learn.predict(img)

    st.subheader(f"Prediction: {pred}")
    st.write(f"Confidence: {float(probs[idx]):.1%}")

    st.write("All classes:")
    results = {str(label): float(p) for label, p in zip(learn.dls.vocab, probs)}
    for label, p in sorted(results.items(), key=lambda x: x[1], reverse=True):
        st.progress(p, text=f"{label}: {p:.1%}")
