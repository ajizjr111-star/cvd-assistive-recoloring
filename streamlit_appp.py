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
        "accent": "#2dd4bf",
        "glow": "rgba(45, 212, 191, 0.28)",
        "matrix": np.array([
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ], dtype=np.float32),
    },
    "Protanopia": {
        "badge": "Red-Cone Deficiency (L-Cone)",
        "accent": "#fb7185",
        "glow": "rgba(251, 113, 133, 0.28)",
        "matrix": np.array([
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ], dtype=np.float32),
    },
    "Tritanopia": {
        "badge": "Blue-Cone Deficiency (S-Cone)",
        "accent": "#60a5fa",
        "glow": "rgba(96, 165, 250, 0.28)",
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
                transform: translateY(16px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @keyframes auraShift {
            0%, 100% {
                background-position: 0% 50%;
            }
            50% {
                background-position: 100% 50%;
            }
        }

        @keyframes pulseGlow {
            0%, 100% {
                transform: scale(1);
                box-shadow: 0 0 0 0 rgba(56, 189, 248, 0.65);
            }
            50% {
                transform: scale(1.25);
                box-shadow: 0 0 12px 3px rgba(192, 132, 252, 0.45);
            }
        }

        .stApp {
            background-color: #070b16;
            background-image:
                radial-gradient(circle at 12% 14%, rgba(139, 92, 246, 0.22), transparent 36%),
                radial-gradient(circle at 86% 18%, rgba(6, 182, 212, 0.20), transparent 38%),
                radial-gradient(circle at 75% 82%, rgba(236, 72, 153, 0.16), transparent 40%),
                radial-gradient(circle at 22% 85%, rgba(16, 185, 129, 0.14), transparent 38%);
            color: #f1f5f9;
        }

        .stApp, .stMarkdown, p, label, span, h1, h2, h3 {
            color: #f1f5f9;
        }

        .hero-banner {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, rgba(17, 24, 39, 0.92), rgba(30, 27, 75, 0.78));
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 20px;
            padding: 1.45rem 1.7rem;
            margin: 0.4rem 0 1.25rem 0;
            box-shadow: 0 20px 40px -20px rgba(0, 0, 0, 0.75);
            animation: fadeUp 0.5s ease-out both;
        }

        .hero-banner::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, #f43f5e, #f59e0b, #10b981, #06b6d4, #8b5cf6, #ec4899);
            background-size: 220% 100%;
            animation: auraShift 6s ease infinite;
        }

        .hero-title {
            font-size: 1.7rem;
            font-weight: 750;
            margin: 0 0 0.3rem 0;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #ffffff 0%, #bae6fd 45%, #e9d5ff 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-sub {
            font-size: 0.95rem;
            color: #cbd5e1;
            margin: 0;
        }

        .mode-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            margin-top: 0.85rem;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.3);
            font-size: 0.83rem;
            font-weight: 600;
            color: #f8fafc;
        }

        .mode-dot {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            animation: pulseGlow 2.2s infinite ease-in-out;
        }

        section[data-testid="stFileUploaderDropzone"] {
            background: linear-gradient(145deg, rgba(30, 41, 59, 0.78), rgba(15, 23, 42, 0.92)) !important;
            border: 1.5px dashed rgba(56, 189, 248, 0.55) !important;
            border-radius: 16px !important;
            padding: 1rem 1.2rem !important;
            transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease !important;
        }

        section[data-testid="stFileUploaderDropzone"]:hover {
            transform: translateY(-2px);
            border-color: #c084fc !important;
            box-shadow: 0 12px 26px -12px rgba(168, 85, 247, 0.45);
        }

        div[data-testid="stSelectbox"] > div > div {
            background-color: rgba(15, 23, 42, 0.88) !important;
            border: 1px solid rgba(148, 163, 184, 0.32) !important;
            border-radius: 12px !important;
            color: #f8fafc !important;
        }

        div[data-testid="stVerticalBlock"] > div:has(> div[data-testid="stImage"]) {
            background: linear-gradient(160deg, rgba(17, 24, 39, 0.92), rgba(15, 23, 42, 0.84));
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 18px;
            padding: 0.95rem;
            box-shadow: 0 14px 28px -18px rgba(0, 0, 0, 0.8);
            transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
            animation: fadeUp 0.55s ease-out both;
        }

        div[data-testid="stVerticalBlock"] > div:has(> div[data-testid="stImage"]):hover {
            transform: translateY(-5px);
            border-color: rgba(192, 132, 252, 0.65);
            box-shadow: 0 20px 36px -14px rgba(139, 92, 246, 0.35);
        }

        div[data-testid="stImage"] img {
            border-radius: 12px;
        }

        div[data-testid="stDownloadButton"] > button {
            background: linear-gradient(90deg, #7c3aed, #06b6d4) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 12px !important;
            font-weight: 600 !important;
            padding: 0.55rem 1.15rem !important;
            box-shadow: 0 10px 22px -10px rgba(6, 182, 212, 0.65) !important;
            transition: transform 0.2s ease, filter 0.2s ease !important;
        }

        div[data-testid="stDownloadButton"] > button:hover {
            transform: translateY(-2px);
            filter: brightness(1.08);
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
        "Drop an image here or browse (defaults to sample Ishihara plate)",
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
    <div class="hero-banner" style="box-shadow: 0 20px 42px -18px {meta['glow']};">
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
            f"<div style='animation-delay:{idx * 0.09}s;'>",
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
