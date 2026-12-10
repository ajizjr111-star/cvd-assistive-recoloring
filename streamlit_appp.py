import io
import numpy as np
from PIL import Image
import onnxruntime as ort
import streamlit as st

st.set_page_config(
    page_title="CVD Assistive Recoloring (U-Net)",
    page_icon="🎨",
    layout="wide",
)

CVD_META = {
    "Deuteranopia": {
        "badge": "Green-Cone Deficiency (M-Cone)",
        "accent": "#0d9488",
        "matrix": np.array([
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ], dtype=np.float32),
    },
    "Protanopia": {
        "badge": "Red-Cone Deficiency (L-Cone)",
        "accent": "#e11d48",
        "matrix": np.array([
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ], dtype=np.float32),
    },
    "Tritanopia": {
        "badge": "Blue-Cone Deficiency (S-Cone)",
        "accent": "#2563eb",
        "matrix": np.array([
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ], dtype=np.float32),
    },
}

st.markdown(
    """
    <style>
        @keyframes fadeUp {
            from {
                opacity: 0;
                transform: translateY(14px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @keyframes pulseDot {
            0%, 100% { transform: scale(1); opacity: 1; }
            50% { transform: scale(1.25); opacity: 0.65; }
        }

        .stApp {
            background: radial-gradient(circle at top right, #eef2ff 0%, #f8fafc 45%, #f1f5f9 100%);
        }

        .hero-banner {
            position: relative;
            overflow: hidden;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 18px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 10px 25px -15px rgba(15, 23, 42, 0.14);
            animation: fadeUp 0.45s ease-out both;
        }

        .hero-banner::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, #ef4444, #f59e0b, #10b981, #3b82f6, #8b5cf6);
        }

        .hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.02em;
        }

        .hero-sub {
            font-size: 0.95rem;
            color: #475569;
            margin: 0;
        }

        .mode-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            margin-top: 0.75rem;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            background: #f1f5f9;
            border: 1px solid #cbd5e1;
            font-size: 0.82rem;
            font-weight: 600;
            color: #1e293b;
        }

        .mode-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            animation: pulseDot 2s infinite ease-in-out;
        }

        div[data-testid="stVerticalBlock"] > div:has(> div[data-testid="stImage"]) {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 0.9rem;
            box-shadow: 0 8px 20px -14px rgba(15, 23, 42, 0.16);
            transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
            animation: fadeUp 0.55s ease-out both;
        }

        div[data-testid="stVerticalBlock"] > div:has(> div[data-testid="stImage"]):hover {
            transform: translateY(-4px);
            border-color: #94a3b8;
            box-shadow: 0 16px 28px -14px rgba(15, 23, 42, 0.22);
        }

        div[data-testid="stImage"] img {
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(
        x <= 0.04045,
        x / 12.92,
        ((np.clip(x, 0.04045, 1.0) + 0.055) / 1.055) ** 2.4,
    )

def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, 0.0, 1.0)
    out = np.where(
        x_c <= 0.0031308,
        12.92 * x_c,
        1.055 * (np.clip(x_c, 0.0031308, 1.0) ** (1.0 / 2.4)) - 0.055,
    )
    return np.clip(out, 0.0, 1.0)

def simulate_cvd(img_rgb: np.ndarray, cvd_type: str) -> np.ndarray:
    lin = srgb_to_linear(img_rgb)
    sim_lin = np.einsum("ij,hwj->hwi", CVD_META[cvd_type]["matrix"], lin)
    return linear_to_srgb(sim_lin)

@st.cache_resource
def load_session(cvd_type: str) -> ort.InferenceSession:
    return ort.InferenceSession(
        f"recolor_{cvd_type.lower()}.onnx",
        providers=["CPUExecutionProvider"],
    )

col_ctrl_1, col_ctrl_2 = st.columns([2, 1])
with col_ctrl_1:
    uploaded = st.file_uploader(
        "Upload an image (or leave blank to use sample Ishihara plate)",
        type=["png", "jpg", "jpeg", "webp"],
    )
with col_ctrl_2:
    cvd_choice = st.selectbox(
        "Select Color Vision Deficiency",
        ["Deuteranopia", "Protanopia", "Tritanopia"],
    )

meta = CVD_META[cvd_choice]
st.markdown(
    f"""
    <div class="hero-banner">
        <h1 class="hero-title">Assistive Deep Learning Image Recoloring (U-Net)</h1>
        <p class="hero-sub">ONNX U-Net inference paired with Machado linear-RGB CVD simulation</p>
        <div class="mode-pill">
            <span class="mode-dot" style="background:{meta['accent']};"></span>
            <span>Active Mode: {cvd_choice} · {meta['badge']}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

pil_img = Image.open(uploaded).convert("RGB") if uploaded else Image.open("sample_ishihara_7.png").convert("RGB")
orig_rgb = np.asarray(pil_img.resize((256, 256)), dtype=np.float32) / 255.0

unassisted_rgb = simulate_cvd(orig_rgb, cvd_choice)

with st.spinner(f"Running {cvd_choice} U-Net recoloring..."):
    session = load_session(cvd_choice)
    input_name = session.get_inputs()[0].name
    chw = np.transpose(orig_rgb, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
    recolored_chw = session.run(None, {input_name: chw})[0][0]
    recolored_rgb = np.clip(np.transpose(recolored_chw, (1, 2, 0)), 0.0, 1.0)
    assisted_rgb = simulate_cvd(recolored_rgb, cvd_choice)

cols = st.columns(4, gap="medium")
panels = [
    ("1. Original", orig_rgb, "Reference input image"),
    ("2. Unassisted CVD", unassisted_rgb, f"Simulated {cvd_choice} view"),
    ("3. U-Net Recolored", recolored_rgb, "Assistive output before simulation"),
    ("4. Assisted CVD View", assisted_rgb, f"Simulated {cvd_choice} after recoloring"),
]

for idx, (col, (label, arr, caption)) in enumerate(zip(cols, panels)):
    with col:
        st.markdown(
            f"<div style='animation-delay:{idx * 0.08}s;'>",
            unsafe_allow_html=True,
        )
        st.markdown(f"### {label}")
        st.caption(caption)
        st.image((arr * 255).astype(np.uint8), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

recolored_pil = Image.fromarray((recolored_rgb * 255).astype(np.uint8))
buf = io.BytesIO()
recolored_pil.save(buf, format="PNG")
st.download_button(
    label=f"Download Recolored Image ({cvd_choice})",
    data=buf.getvalue(),
    file_name=f"recolored_{cvd_choice.lower()}.png",
    mime="image/png",
)
