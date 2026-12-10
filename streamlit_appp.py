import io
import numpy as np
from PIL import Image
import onnxruntime as ort
import streamlit as st

st.set_page_config(
    page_title="CVD Assistive Recoloring (U-Net)",
    page_icon="🔴",
    layout="wide",
)

CVD_INFO = {
    "Deuteranopia": {
        "keyword": "Deuteranopia · M-Cone (Green) Shift",
        "short": "Missing medium-wavelength (green) cones; red-green & yellow-green hues compress.",
        "accent": "#ef4444",
        "secondary": "#10b981",
        "glow": "rgba(239, 68, 68, 0.32)",
        "matrix": np.array([
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ], dtype=np.float32),
    },
    "Protanopia": {
        "keyword": "Protanopia · L-Cone (Red) Loss",
        "short": "Missing long-wavelength (red) cones; deep reds darken and shift toward olive/brown.",
        "accent": "#f43f5e",
        "secondary": "#38bdf8",
        "glow": "rgba(244, 63, 94, 0.32)",
        "matrix": np.array([
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ], dtype=np.float32),
    },
    "Tritanopia": {
        "keyword": "Tritanopia · S-Cone (Blue) Shift",
        "short": "Missing short-wavelength (blue) cones; blue-yellow pairs shift toward cyan/rose.",
        "accent": "#fb7185",
        "secondary": "#a855f7",
        "glow": "rgba(251, 113, 133, 0.28)",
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

        @keyframes crimsonSweep {
            0%, 100% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
        }

        @keyframes pulseRed {
            0%, 100% {
                transform: scale(1);
                box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.75);
            }
            50% {
                transform: scale(1.25);
                box-shadow: 0 0 12px 3px rgba(244, 63, 94, 0.5);
            }
        }

        /* Black + Red + Multi-color ambient canvas */
        .stApp {
            background-color: #06070b;
            background-image:
                radial-gradient(circle at 10% 12%, rgba(220, 38, 38, 0.24), transparent 36%),
                radial-gradient(circle at 88% 16%, rgba(168, 85, 247, 0.16), transparent 38%),
                radial-gradient(circle at 80% 85%, rgba(6, 182, 212, 0.15), transparent 40%),
                radial-gradient(circle at 18% 88%, rgba(245, 158, 11, 0.13), transparent 38%);
            color: #f8fafc;
        }

        header[data-testid="stHeader"] {
            background: rgba(6, 7, 11, 0.9) !important;
            border-bottom: 1px solid rgba(239, 68, 68, 0.22);
        }

        header[data-testid="stHeader"] * {
            color: #f8fafc !important;
        }

        .block-container {
            padding-top: 2rem !important;
            padding-bottom: 2.5rem !important;
        }

        /* Hero Header */
        .hero-box {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #0d090d 0%, #190910 55%, #110d1d 100%);
            border: 1px solid rgba(239, 68, 68, 0.35);
            border-radius: 20px;
            padding: 1.45rem 1.7rem;
            margin-bottom: 1.15rem;
            animation: fadeUp 0.45s ease-out both;
        }

        .hero-box::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, #dc2626, #ff2a5f, #f59e0b, #10b981, #06b6d4, #a855f7, #dc2626);
            background-size: 240% 100%;
            animation: crimsonSweep 5.5s linear infinite;
        }

        .hero-title {
            font-size: 1.72rem;
            font-weight: 800;
            margin: 0 0 0.3rem 0;
            letter-spacing: -0.02em;
            color: #ffffff;
        }

        .hero-sub {
            font-size: 0.95rem;
            color: #e2e8f0;
            margin: 0 0 0.85rem 0;
        }

        .active-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            background: rgba(239, 68, 68, 0.16);
            border: 1px solid rgba(248, 113, 113, 0.55);
            font-size: 0.84rem;
            font-weight: 700;
            color: #fecaca;
        }

        .red-dot {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            background: #ef4444;
            animation: pulseRed 2s infinite ease-in-out;
        }

        /* Keyword Glossary Strip */
        .kw-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 0.75rem;
            margin-bottom: 1.25rem;
            animation: fadeUp 0.5s ease-out both;
        }

        .kw-card {
            background: rgba(14, 13, 20, 0.92);
            border: 1px solid rgba(239, 68, 68, 0.25);
            border-left: 4px solid #ef4444;
            border-radius: 14px;
            padding: 0.75rem 0.9rem;
            transition: transform 0.2s ease, border-color 0.2s ease;
        }

        .kw-card:hover {
            transform: translateY(-3px);
            border-color: #f87171;
        }

        .kw-tag {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            padding: 0.16rem 0.5rem;
            border-radius: 6px;
            margin-bottom: 0.35rem;
        }

        .kw-desc {
            font-size: 0.8rem;
            color: #cbd5e1;
            line-height: 1.35;
            margin: 0;
        }

        /* Labels & Inputs */
        label, div[data-testid="stRadio"] > label {
            color: #f8fafc !important;
            font-weight: 650 !important;
        }

        section[data-testid="stFileUploaderDropzone"] {
            background: linear-gradient(145deg, #12090e, #0c0f1a) !important;
            border: 1.5px dashed #ef4444 !important;
            border-radius: 16px !important;
            padding: 0.95rem 1.15rem !important;
            transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease !important;
        }

        section[data-testid="stFileUploaderDropzone"]:hover {
            transform: translateY(-2px);
            border-color: #38bdf8 !important;
            box-shadow: 0 12px 26px -12px rgba(239, 68, 68, 0.5);
        }

        section[data-testid="stFileUploaderDropzone"] * {
            color: #f1f5f9 !important;
        }

        section[data-testid="stFileUploaderDropzone"] button {
            background: linear-gradient(90deg, #dc2626, #9333ea) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
        }

        /* Selectbox control & popover options */
        div[data-testid="stSelectbox"] > div > div {
            background-color: #120c14 !important;
            border: 1px solid rgba(239, 68, 68, 0.5) !important;
            border-radius: 12px !important;
            color: #ffffff !important;
        }

        div[data-testid="stSelectbox"] > div > div * {
            color: #ffffff !important;
        }

        ul[data-testid="stSelectboxVirtualDropdown"],
        div[data-baseweb="popover"] ul,
        div[data-baseweb="popover"] li {
            background-color: #11131d !important;
            color: #f8fafc !important;
        }

        div[data-baseweb="popover"] li:hover {
            background-color: rgba(239, 68, 68, 0.28) !important;
            color: #ffffff !important;
        }

        /* Metric Strip */
        .metric-card {
            background: linear-gradient(145deg, rgba(20, 10, 16, 0.94), rgba(12, 16, 28, 0.92));
            border: 1px solid rgba(239, 68, 68, 0.28);
            border-radius: 14px;
            padding: 0.8rem 1rem;
            margin-bottom: 1.15rem;
        }

        .metric-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #fca5a5;
            font-weight: 700;
        }

        .metric-val {
            font-size: 1.25rem;
            font-weight: 800;
            color: #ffffff;
            margin-top: 0.15rem;
        }

        /* Image Panel Cards */
        .panel-card {
            background: linear-gradient(160deg, rgba(18, 10, 16, 0.95), rgba(10, 14, 24, 0.92));
            border: 1px solid rgba(239, 68, 68, 0.25);
            border-radius: 18px;
            padding: 0.95rem 1rem 1rem 1rem;
            box-shadow: 0 14px 30px -18px rgba(0, 0, 0, 0.9);
            transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
            animation: fadeUp 0.55s ease-out both;
            height: 100%;
        }

        .panel-card:hover {
            transform: translateY(-4px);
            border-color: #ef4444;
            box-shadow: 0 18px 34px -14px rgba(239, 68, 68, 0.35);
        }

        .panel-title {
            font-size: 1.06rem;
            font-weight: 750;
            color: #ffffff;
            margin: 0 0 0.2rem 0;
        }

        .panel-caption {
            font-size: 0.82rem;
            color: #cbd5e1;
            margin: 0 0 0.75rem 0;
        }

        div[data-testid="stImage"] img {
            border-radius: 12px;
        }

        /* Buttons */
        div[data-testid="stDownloadButton"] > button {
            background: linear-gradient(90deg, #dc2626, #e11d48, #7c3aed) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 12px !important;
            font-weight: 700 !important;
            padding: 0.58rem 1.2rem !important;
            box-shadow: 0 10px 24px -10px rgba(220, 38, 38, 0.7) !important;
            transition: transform 0.2s ease, filter 0.2s ease !important;
        }

        div[data-testid="stDownloadButton"] > button:hover {
            transform: translateY(-2px);
            filter: brightness(1.1);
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
    sim_lin = np.einsum("ij,hwj->hwi", CVD_INFO[cvd_type]["matrix"], lin)
    return linear_to_srgb(sim_lin)

@st.cache_resource
def load_session(cvd_type: str) -> ort.InferenceSession:
    return ort.InferenceSession(
        f"recolor_{cvd_type.lower()}.onnx",
        providers=["CPUExecutionProvider"],
    )

col_c1, col_c2, col_c3 = st.columns([1.8, 1.1, 1.1], gap="medium")
with col_c1:
    uploaded = st.file_uploader(
        "Upload Image",
        type=["png", "jpg", "jpeg", "webp"],
        help="Leave empty to run on sample_ishihara_7.png.",
    )
with col_c2:
    cvd_choice = st.selectbox(
        "CVD Type Keyword",
        ["Deuteranopia", "Protanopia", "Tritanopia"],
    )
with col_c3:
    layout_mode = st.radio(
        "Comparison Layout",
        ["4-Panel Grid", "Focus (Before vs. Assisted)"],
        horizontal=False,
    )

info = CVD_INFO[cvd_choice]

st.markdown(
    f"""
    <div class="hero-box" style="box-shadow: 0 20px 44px -18px {info['glow']};">
        <h1 class="hero-title">Assistive Deep Learning Image Recoloring (U-Net)</h1>
        <p class="hero-sub"><b>U-Net</b> · <b>ONNX Runtime</b> · <b>Machado Linear-RGB CVD Simulation</b></p>
        <div class="active-chip">
            <span class="red-dot"></span>
            <span>ACTIVE KEYWORD: {info['keyword']}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Highlighted CVD & Architecture Keywords directly on the page
st.markdown(
    """
    <div class="kw-grid">
        <div class="kw-card" style="border-left-color:#ef4444;">
            <span class="kw-tag" style="background:rgba(239,68,68,0.2); color:#fca5a5;">Keyword · Deuteranopia</span>
            <p class="kw-desc">Green M-cone deficiency; red and green elements shift toward similar olive/tan tones.</p>
        </div>
        <div class="kw-card" style="border-left-color:#f59e0b;">
            <span class="kw-tag" style="background:rgba(245,158,11,0.2); color:#fcd34d;">Keyword · Protanopia</span>
            <p class="kw-desc">Red L-cone deficiency; red tones lose brightness and merge with dark/olive shades.</p>
        </div>
        <div class="kw-card" style="border-left-color:#06b6d4;">
            <span class="kw-tag" style="background:rgba(6,182,212,0.2); color:#67e8f9;">Keyword · Tritanopia</span>
            <p class="kw-desc">Blue S-cone deficiency; blue and yellow regions shift across cyan and rose axes.</p>
        </div>
        <div class="kw-card" style="border-left-color:#a855f7;">
            <span class="kw-tag" style="background:rgba(168,85,247,0.2); color:#e9d5ff;">Keyword · U-Net + Machado</span>
            <p class="kw-desc">Encoder-decoder ONNX recoloring paired with linear-space Machado cone simulation.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

pil_img = Image.open(uploaded).convert("RGB") if uploaded else Image.open("sample_ishihara_7.png").convert("RGB")
orig_rgb = np.asarray(pil_img.resize((256, 256)), dtype=np.float32) / 255.0

unassisted_rgb = simulate_cvd(orig_rgb, cvd_choice)

with st.spinner(f"Running {cvd_choice} U-Net inference..."):
    session = load_session(cvd_choice)
    input_name = session.get_inputs()[0].name
    chw = np.transpose(orig_rgb, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
    recolored_chw = session.run(None, {input_name: chw})[0][0]
    recolored_rgb = np.clip(np.transpose(recolored_chw, (1, 2, 0)), 0.0, 1.0)
    assisted_rgb = simulate_cvd(recolored_rgb, cvd_choice)

# Unique feature: quantitative shift & contrast metrics
recolor_shift = float(np.mean(np.abs(recolored_rgb - orig_rgb)) * 100.0)
assisted_gain = float(np.mean(np.abs(assisted_rgb - unassisted_rgb)) * 100.0)
orig_contrast = float(np.std(orig_rgb) * 100.0)
assisted_contrast = float(np.std(assisted_rgb) * 100.0)

m1, m2, m3 = st.columns(3, gap="medium")
with m1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">U-Net Recolor Shift</div>
            <div class="metric-val">{recolor_shift:.2f}% <span style="font-size:0.8rem; color:#94a3b8;">mean RGB Δ</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Assisted View Change vs. Unassisted</div>
            <div class="metric-val">{assisted_gain:.2f}% <span style="font-size:0.8rem; color:#67e8f9;">{cvd_choice}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Assisted Tonal Spread (Std Dev)</div>
            <div class="metric-val">{assisted_contrast:.1f}% <span style="font-size:0.8rem; color:#fcd34d;">(Orig: {orig_contrast:.1f}%)</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if layout_mode == "4-Panel Grid":
    cols = st.columns(4, gap="medium")
    panels = [
        ("1. Original", orig_rgb, "Reference input image"),
        ("2. Unassisted CVD", unassisted_rgb, f"Simulated {cvd_choice} view"),
        ("3. U-Net Recolored", recolored_rgb, "U-Net recolored output"),
        ("4. Assisted CVD View", assisted_rgb, f"Simulated {cvd_choice} after recoloring"),
    ]
else:
    cols = st.columns(2, gap="large")
    panels = [
        ("2. Unassisted CVD", unassisted_rgb, f"Before assistance ({cvd_choice})"),
        ("4. Assisted CVD View", assisted_rgb, f"After U-Net recoloring ({cvd_choice})"),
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

dl1, dl2 = st.columns([1, 3], gap="medium")
with dl1:
    recolored_pil = Image.fromarray((recolored_rgb * 255).astype(np.uint8))
    buf_rec = io.BytesIO()
    recolored_pil.save(buf_rec, format="PNG")
    st.download_button(
        label=f"Download Recolored ({cvd_choice})",
        data=buf_rec.getvalue(),
        file_name=f"recolored_{cvd_choice.lower()}.png",
        mime="image/png",
    )
with dl2:
    assisted_pil = Image.fromarray((assisted_rgb * 255).astype(np.uint8))
    buf_ast = io.BytesIO()
    assisted_pil.save(buf_ast, format="PNG")
    st.download_button(
        label=f"Download Assisted CVD View ({cvd_choice})",
        data=buf_ast.getvalue(),
        file_name=f"assisted_{cvd_choice.lower()}.png",
        mime="image/png",
    )
