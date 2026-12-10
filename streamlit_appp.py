import numpy as np
from PIL import Image
import onnxruntime as ort
import streamlit as st

st.set_page_config(page_title="CVD Assistive Recoloring (U-Net)", layout="wide")
st.title("Assistive Deep Learning Image Recoloring (U-Net)")
st.caption("ONNX U-Net inference paired with Machado linear-RGB CVD simulation")

CVD_MATRICES = {
    "Protanopia": np.array([
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ], dtype=np.float32),
    "Deuteranopia": np.array([
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ], dtype=np.float32),
    "Tritanopia": np.array([
        [1.255528, -0.076749, -0.178779],
        [-0.078411, 0.930809, 0.147602],
        [0.004733, 0.691367, 0.303900],
    ], dtype=np.float32),
}

def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((np.clip(x, 0.04045, 1.0) + 0.055) / 1.055) ** 2.4)

def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, 0.0, 1.0)
    out = np.where(x_c <= 0.0031308, 12.92 * x_c, 1.055 * (np.clip(x_c, 0.0031308, 1.0) ** (1.0 / 2.4)) - 0.055)
    return np.clip(out, 0.0, 1.0)

def simulate_cvd(img_rgb: np.ndarray, cvd_type: str) -> np.ndarray:
    lin = srgb_to_linear(img_rgb)
    sim_lin = np.einsum("ij,hwj->hwi", CVD_MATRICES[cvd_type], lin)
    return linear_to_srgb(sim_lin)

@st.cache_resource
def load_session(cvd_type: str) -> ort.InferenceSession:
    return ort.InferenceSession(f"recolor_{cvd_type.lower()}.onnx", providers=["CPUExecutionProvider"])

uploaded = st.file_uploader("Upload an image (or leave blank to use sample Ishihara plate)", type=["png", "jpg", "jpeg", "webp"])
cvd_choice = st.selectbox("Select Color Vision Deficiency", ["Deuteranopia", "Protanopia", "Tritanopia"])

pil_img = Image.open(uploaded).convert("RGB") if uploaded else Image.open("sample_ishihara_7.png").convert("RGB")
orig_rgb = np.asarray(pil_img.resize((256, 256)), dtype=np.float32) / 255.0

unassisted_rgb = simulate_cvd(orig_rgb, cvd_choice)

session = load_session(cvd_choice)
input_name = session.get_inputs()[0].name
chw = np.transpose(orig_rgb, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
recolored_chw = session.run(None, {input_name: chw})[0][0]
recolored_rgb = np.clip(np.transpose(recolored_chw, (1, 2, 0)), 0.0, 1.0)
assisted_rgb = simulate_cvd(recolored_rgb, cvd_choice)

cols = st.columns(4)
panels = [
    ("1. Original", orig_rgb),
    ("2. Unassisted CVD", unassisted_rgb),
    ("3. U-Net Recolored", recolored_rgb),
    ("4. Assisted CVD View", assisted_rgb),
]
for col, (label, arr) in zip(cols, panels):
    with col:
        st.subheader(label)
        st.image((arr * 255).astype(np.uint8), use_container_width=True)
