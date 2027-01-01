import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from models.final_architecture import StackedDepthwiseSeparableConvGapCNN, grad_cam
from models.Shallow_CNN_GAP import ShallowCNN_GAP

ROOT = Path(__file__).parent
WEIGHTS = ROOT / "exported_model_versions"
NUM_CLASSES = 39
IMG_SIZE = 128

MODELS = {
    **{f"Final architecture — pruned v{i}": (StackedDepthwiseSeparableConvGapCNN, f"final_arch_pruned_v{i}.pth")
       for i in range(7, 0, -1) if i != 2},  # v2 checkpoint is broken (unpruned shape, random predictions)
    "Final architecture (unpruned)": (StackedDepthwiseSeparableConvGapCNN, "final_arch.pth"),
    "Shallow CNN + GAP": (ShallowCNN_GAP, "gap-stacked-convolutions-cnn.pth"),
}

transform = Compose([
    Resize((IMG_SIZE, IMG_SIZE)),
    ToTensor(),
    Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


@st.cache_data
def load_classes():
    mapping = json.loads((ROOT / "legacy" / "class_mapping.json").read_text())
    return [mapping[str(i)] for i in range(len(mapping))]


@st.cache_resource
def load_model(name):
    arch, filename = MODELS[name]
    state = torch.load(WEIGHTS / filename, map_location="cpu", weights_only=False)
    model = arch(num_classes=NUM_CLASSES)
    if "full_state_dict" in state:  # saved with torch_pruning's tp.state_dict
        import torch_pruning as tp
        model = tp.load_state_dict(model, state_dict=state)
    else:
        model.load_state_dict(state)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    return model, n_params


def pretty(label):
    plant, _, condition = label.partition("___")
    plant = plant.replace("_", " ").replace(",", "")
    condition = condition.replace("_", " ").strip()
    return plant, condition


def overlay(img, cam, alpha):
    heat = np.array(Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BILINEAR)) / 255.0
    heat_rgb = colormaps["jet"](heat)[..., :3]
    base = np.asarray(img, dtype=np.float32) / 255.0
    return np.uint8((base * (1 - alpha) + heat_rgb * alpha) * 255)


st.set_page_config(page_title="Crop Disease Detection", page_icon="🌿", layout="wide")
st.title("🌿 Crop Disease Detection")
st.caption("Upload a leaf photo — a lightweight depthwise-separable CNN predicts the plant and disease, "
           "and Grad-CAM shows where it looked.")

classes = load_classes()

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", list(MODELS))
    top_k = st.slider("Top-k predictions", 3, 10, 5)
    alpha = st.slider("Heatmap opacity", 0.0, 1.0, 0.45, 0.05)
    cam_layer = st.radio("Grad-CAM layer", ["Last block", "Middle block (finer)"], horizontal=False)
    model, n_params = load_model(model_name)
    size_kb = (WEIGHTS / MODELS[model_name][1]).stat().st_size / 1024
    st.divider()
    c1, c2 = st.columns(2)
    c1.metric("Parameters", f"{n_params:,}")
    c2.metric("File size", f"{size_kb:,.0f} KB")
    with st.expander(f"Supported classes ({len(classes)})"):
        st.write("\n".join(f"- {p} — {c}" if c else f"- {p}" for p, c in map(pretty, classes)))

uploads = st.file_uploader("Leaf image(s)", type=["jpg", "jpeg", "png", "bmp", "webp"],
                           accept_multiple_files=True)

samples = sorted(p for p in (ROOT / "heatmap_test").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and "Copy" not in p.name)
if not uploads and samples and st.button("Try a sample image"):
    st.session_state.sample = str(samples[0])

images = [(u.name, Image.open(u).convert("RGB")) for u in uploads or []]
if not images and "sample" in st.session_state:
    p = Path(st.session_state.sample)
    images = [(p.name, Image.open(p).convert("RGB"))]

if not images:
    st.info("Upload one or more leaf images to get started.")
    st.stop()

k = len(model.features) - 1 if cam_layer.startswith("Middle") else None

for name, img in images:
    x = transform(img).unsqueeze(0)
    cam, logits = grad_cam(model, x, k=k)
    probs = F.softmax(logits, 1)[0]
    top = probs.topk(top_k)
    best_idx, best_p = top.indices[0].item(), top.values[0].item()
    plant, condition = pretty(classes[best_idx])
    healthy = "healthy" in condition.lower()

    st.subheader(name)
    col_img, col_cam, col_res = st.columns([1, 1, 1.2])
    col_img.image(img, caption="Input", width="stretch")
    col_cam.image(overlay(img, cam[0, 0].numpy(), alpha), caption="Grad-CAM", width="stretch")

    with col_res:
        if classes[best_idx] == "Background_without_leaves":
            st.warning("No leaf detected in this image.")
        elif healthy:
            st.success(f"**{plant}** — healthy")
        else:
            st.error(f"**{plant}** — {condition}")
        st.metric("Confidence", f"{best_p:.1%}")
        if best_p < 0.6:
            st.caption("⚠️ Low confidence — try a clearer, well-lit photo of a single leaf.")
        st.markdown("**Top predictions**")
        for i, p in zip(top.indices.tolist(), top.values.tolist()):
            pl, cond = pretty(classes[i])
            st.progress(p, text=f"{pl} — {cond}: {p:.1%}" if cond else f"{pl}: {p:.1%}")
    st.divider()
