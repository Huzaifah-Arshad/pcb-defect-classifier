"""Streamlit demo: PCB defect classifier (MobileNetV3-Small + Grad-CAM).

Run locally:
    streamlit run app.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from gradcam import gradcam_overlay  # noqa: E402
from train import build_model, get_transforms  # noqa: E402

CKPT = ROOT / "models" / "best.pt"
SAMPLES = ROOT / "assets" / "samples"
METRICS = ROOT / "assets" / "metrics.json"

st.set_page_config(page_title="PCB Defect Classifier", page_icon="🔍", layout="wide")


@st.cache_resource
def load_model():
    ckpt = torch.load(CKPT, map_location="cpu")
    model = build_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["classes"], ckpt.get("img_size", 224)


def pretty(name: str) -> str:
    return name.replace("_", " ").title()


model, classes, img_size = load_model()
tf = get_transforms(train=False)

# Header
st.title("PCB Defect Classifier")
st.caption("MobileNetV3-Small fine-tuned in PyTorch on the Kaggle PCB Defects dataset. "
           "Classifies a cropped defect region into one of 6 types, with Grad-CAM to show where the model looks.")

if METRICS.exists():
    m = json.loads(METRICS.read_text())
    c1, c2, c3 = st.columns(3)
    c1.metric("Test accuracy", f"{m['accuracy'] * 100:.2f}%")
    c2.metric("Macro F1", f"{m['macro_f1']:.4f}")
    c3.metric("Test crops", m["n"])

# Sidebar input
st.sidebar.header("Input")
source = st.sidebar.radio("Image source", ["Sample", "Upload"])
img = None
if source == "Sample":
    sample_files = sorted(SAMPLES.glob("*.jpg"))
    if sample_files:
        choice = st.sidebar.selectbox("Sample defect", sample_files, format_func=lambda p: pretty(p.stem))
        img = Image.open(choice).convert("RGB")
    else:
        st.sidebar.warning("No samples found in assets/samples/")
else:
    up = st.sidebar.file_uploader("Upload a cropped defect image", type=["jpg", "jpeg", "png", "bmp"])
    if up:
        img = Image.open(up).convert("RGB")
show_cam = st.sidebar.toggle("Show Grad-CAM", value=True)
st.sidebar.info("The model is trained on close-up crops of single defects, not full boards. "
                "Upload a tight crop for meaningful results.")

if img is None:
    st.info("Pick a sample or upload an image from the sidebar.")
    st.stop()

# Inference
img_resized = img.resize((img_size, img_size), Image.LANCZOS)
x = tf(img_resized).unsqueeze(0)
with torch.no_grad():
    probs = torch.softmax(model(x), dim=1)[0].numpy()
pred = int(probs.argmax())

col_in, col_cam, col_pred = st.columns([1, 1, 1.4], gap="large")
col_in.image(img_resized, caption="Input (224×224)", width="stretch")
if show_cam:
    rgb = np.asarray(img_resized, dtype=np.float32) / 255.0
    col_cam.image(gradcam_overlay(model, x, rgb, pred), caption="Grad-CAM", width="stretch")

with col_pred:
    st.subheader(f"Prediction: {pretty(classes[pred])}")
    st.metric("Confidence", f"{probs[pred] * 100:.1f}%")
    df = pd.DataFrame({"Defect": [pretty(c) for c in classes], "Probability": probs}).set_index("Defect")
    st.bar_chart(df, horizontal=True, height=260)

top3 = probs.argsort()[::-1][:3]
st.table(pd.DataFrame({"Defect": [pretty(classes[i]) for i in top3],
                       "Confidence": [f"{probs[i] * 100:.2f}%" for i in top3]}))

with st.expander("Model details"):
    st.markdown(
        "- **Backbone:** MobileNetV3-Small (ImageNet weights), new 6-class head\n"
        "- **Training:** head-only warm-up, then full fine-tune (AdamW, cosine LR, label smoothing)\n"
        "- **Data:** defect crops from VOC boxes, split by source image to avoid leakage\n"
        "- **Augmentation:** flips, 90° rotations, color jitter"
    )
    cm = ROOT / "assets" / "confusion_matrix.png"
    if cm.exists():
        st.image(str(cm), caption="Confusion matrix (test set)", width=480)
