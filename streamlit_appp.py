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
        "glow": "rgba(45, 212, 191, 0.25)",
        "matrix": np.array([
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ], dtype=np.float32),
    },
    "Protanopia": {
        "badge": "Red-Cone Deficiency (L-Cone)",
        "accent": "#fb7185",
        "glow": "rgba(251, 113, 133, 0.25)",
        "matrix": np.array([
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ], dtype=np.float32),
    },
    "Tritanopia": {
        "badge": "Blue-Cone Deficiency (S-Cone)",
        "accent": "#60a5fa",
        "glow": "rgba(96, 165, 250, 0.25)",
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

        @keyframes auraShift {
            0%, 100% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
        }

        @keyframes pulseGlow {
            0%, 100% {
                transform: scale(1);
                box-shadow: 0 0 0 0 rgba(56, 189, 248, 0.65);
            }
            50% {
                transform: scale(1.22);
                box-shadow: 0 0 10px 2px rgba(192, 132, 252, 0.45);
            }
        }

        /* Dark multi-color background */
        .stApp {
            background-color: #070b16;
            background-image:
                radial-gradient(circle at 12% 14%, rgba(139, 92, 246, 0.22), transparent 36%),
                radial-gradient(circle at 86% 18%, rgba(6, 182, 212, 0.20), transparent 38%),
                radial-gradient(circle at 75% 82%, rgba(236, 72, 153, 0.16), transparent 40%),
                radial-gradient(circle at 22% 85%, rgba(16, 185, 129, 0.14), transparent 38%);
            color: #f8fafc;
        }

        /* Match top Streamlit header to dark theme so Share/icons are legible */
        header[data-testid="stHeader"] {
            background: rgba(7, 11, 22, 0.85) !important;
            backdrop-filter: blur(8px);
        }

        header[data-testid="stHeader"] * {
            color: #f8fafc !important;
        }

        .block-container {
            padding-top: 2.2rem !important;
            padding-bottom: 2.5rem !important;
        }

        /* Hero banner */
        .hero-banner {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, rgba(17, 24, 39, 0.95), rgba(30, 27, 75, 0.85));
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 20px;
            padding: 1.4rem 1.7rem;
            margin-bottom: 1.35rem;
            animation: fadeUp 0.45s ease-out both;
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
            color: #ffffff;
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
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.35);
            font-size: 0.84rem;
            font-weight: 600;
            color: #f8fafc;
        }

        .mode-dot {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            animation: pulseGlow 2.2s infinite ease-in-out;
        }

        /* Field labels */
        div[data-testid="stFileUploader"] label,
        div[data-testid="stSelectbox"] label {
            color: #e2e8f0 !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
        }

        /* Distinct high-contrast dark upload dropzone */
        section[data-testid="stFileUploaderDropzone"] {
            background: linear-gradient(145deg, #111827, #0f172a) !important;
            border: 1.5px dashed #38bdf8 !important;
            border-radius: 16px !important;
            padding: 1rem 1.2rem !important;
            color: #f8fafc !important;
            transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease !important;
        }

        section[data-testid="stFileUploaderDropzone"]:hover {
            transform: translateY(-2px);
            border-color: #c084fc !important;
            box-shadow: 0 12px 26px -12px rgba(168, 85, 247, 0.45);
        }

        section[data-testid="stFileUploaderDropzone"] * {
            color: #e2e8f0 !important;
        }

        section[data-testid="stFileUploaderDropzone"] small,
        section[data-testid="stFileUploaderDropzone"] span {
            color: #cbd5e1 !important;
        }

        section[data-testid="stFileUploaderDropzone"] button {
            background: linear-gradient(90deg, #0284c7, #7c3aed) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
        }

        /* Selectbox styling & crisp text */
        div[data-testid="stSelectbox"] > div > div {
            background-color: #111827 !important;
            border: 1px solid rgba(148, 163, 184, 0.4) !important;
            border-radius: 12px !important;
            color: #ffffff !important;
        }

        div[data-testid="stSelectbox"] > div > div * {
            color: #ffffff !important;
        }

        /* Panel cards */
        .panel-card {
            background: linear-gradient(160deg, rgba(17, 24, 39, 0.94), rgba(15, 23, 42, 0.88));
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 18px;
            padding: 0.95rem 1rem 1rem 1rem;
            box-shadow: 0 14px 28px -18px rgba(0, 0, 0, 0.85);
            transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
            animation: fadeUp 0.55s ease-out both;
            height: 100%;
        }

        .panel-card:hover {
            transform: translateY(-4px);
            border-color: rgba(192, 132, 252, 0.65);
            box-shadow: 0 20px 36px -14px rgba(139, 92, 246, 0.35);
        }

        .panel-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #ffffff;
            margin: 0 0 0.2rem 0;
        }

        .panel-caption {
            font-size: 0.84rem;
            color: #94a3b8;
            margin: 0 0 0.75rem 0;
        }

        div[data-testid="stImage"] img {
            border-radius: 12px;
        }

        /* Download button */
        div[data-testid="stDownloadButton"] {
            margin-top: 1.35rem;
        }

        div[data-testid="stDownloadButton"] > button {
            background: linear-gradient(90deg, #7c3aed, #06b6d4) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 12px !important;
            font-weight: 600 !important;
            padding: 0.6rem 1.25rem !important;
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

# Controls first
col_ctrl_1, col_ctrl_2 = st.columns([2, 1], gap="large")
with col_ctrl_1:
    uploaded = st.file_uploader(
        "Upload Image",
        type=["png", "jpg", "jpeg", "webp"],
        help="Leave blank to use the built-in sample Ishihara plate.",
    )
with col_ctrl_2:
    cvd_choice = st.selectbox(
        "Color Vision Deficiency Mode",
        ["Deuteranopia", "Protanopia", "Tritanopia"],
    )

# Hero banner directly above the 4-panel grid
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
            f"""
            <div class="panel-card" style="animation-delay:{idx * 0.08}s;">
                <div class="panel-title">{label}</div>
                <div class="panel-caption">{caption}</div>
            """,
            unsafe_allow_html=True,
        )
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
