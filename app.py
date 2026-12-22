import glob
import os
import cv2
import numpy as np
import streamlit as st
from PIL import Image

import torch
import torch.nn.functional as F
import timm
import matplotlib.pyplot as plt

# ==========================================
# KONFIGURACIJA STRANICE I STILA (FOVELUM)
# ==========================================
st.set_page_config(
    page_title="Fovelum - Detekcija dijabetičke retinopatije",
    page_icon="icon.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 3.5rem;
            padding-bottom: 2rem;
            max-width: 1180px;
        }
        /* Uže i čišći razmaci u sidebaru */
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem;
            padding-left: 1.2rem;
            padding-right: 1.2rem;
        }
        section[data-testid="stSidebar"] hr {
            margin: 1rem 0;
        }
        .sidebar-title {
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #6B7280;
            margin-bottom: 0.5rem;
        }
        .main-title {
            font-size: 2.5rem;
            font-weight: 800;
            letter-spacing: -1px;
            line-height: 1.15;
            margin-bottom: 0.25rem;
        }
        .brand-dark { color: #5C1A0B; }
        .brand-accent { color: #E06324; }
        .subtitle {
            color: #6B7280;
            font-size: 0.92rem;
            font-weight: 500;
            letter-spacing: 0.2px;
            margin-top: 0.35rem;
            margin-bottom: 1.1rem;
        }
        .disclaimer-box {
            background-color: #FAF6F3;
            border: 1px solid #EFE4DC;
            border-left: 3px solid #E06324;
            padding: 0.7rem 1rem;
            border-radius: 6px;
            font-size: 0.85rem;
            color: #4A352A;
            margin-bottom: 1.4rem;
        }
        .status-card {
            padding: 1.1rem 1.25rem;
            border-radius: 10px;
            margin-bottom: 1rem;
        }
        .status-referable {
            background-color: #FDF2F2;
            border: 1px solid #F8CACA;
            color: #8B1E1E;
        }
        .status-safe {
            background-color: #F2F9F4;
            border: 1px solid #C6E6CE;
            color: #1B5E2A;
        }
        .status-eyebrow {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            opacity: 0.8;
            margin-bottom: 0.2rem;
        }
        .status-headline {
            font-size: 1.25rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .status-detail {
            font-size: 0.88rem;
            opacity: 0.9;
        }
        .sample-note {
            background-color: #F6F7F9;
            border-left: 3px solid #64748B;
            padding: 0.65rem 0.9rem;
            border-radius: 4px;
            font-size: 0.85rem;
            color: #334155;
            margin: 0.75rem 0 1rem 0;
        }
        .metric-row {
            display: flex;
            gap: 0.75rem;
            margin-bottom: 0.75rem;
        }
        .metric-card {
            flex: 1;
            background: #FAFAFA;
            border: 1px solid #EAEAEA;
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
        }
        .metric-label {
            font-size: 0.76rem;
            color: #6B7280;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.2rem;
        }
        .metric-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #111827;
        }
        .metric-sub {
            font-size: 0.78rem;
            color: #6B7280;
        }
        .sidebar-stats {
            background: #FFFFFF;
            border: 1px solid #EAEAEA;
            border-radius: 8px;
            padding: 0.85rem 0.95rem;
            font-size: 0.82rem;
            color: #374151;
            line-height: 1.7;
        }
        .sidebar-stats-row {
            display: flex;
            justify-content: space-between;
        }
        .app-footer {
            margin-top: 3rem;
            padding-top: 1.2rem;
            border-top: 1px solid #EAEAEA;
            font-size: 0.82rem;
            color: #6B7280;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 0.75rem;
        }
        .app-footer b {
            color: #374151;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# KONSTANTE IZ PROJEKTA
# ==========================================
CLASS_NAMES = [
    "0 — Nema bolesti",
    "1 — Blaga",
    "2 — Umjerena",
    "3 — Teška",
    "4 — Proliferativna",
]

TEMPERATURE = 1.525       # Naučeno na DDR validacionom skupu
YOUDEN_THRESHOLD = 0.385  # Optimalna radna tačka na DDR validaciji
IMG_SIZE = 512

CHECKPOINT_PATHS = [
    "checkpoints/effnet_b0_ddr_512_seed42_best.pth",
    "checkpoints/effnet_b0_ddr_512_seed123_best.pth",
    "checkpoints/effnet_b0_ddr_512_seed456_best.pth",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE_LABEL = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


# ==========================================
# PREDOBRADA I GRAD-CAM
# ==========================================
def crop_black_borders(pil_img: Image.Image, tol: int = 7) -> Image.Image:
    """Uklanja crne rubove oko kružne mrežnjače i mijenja veličinu na 512x512."""
    img = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if mask.any():
        rows = mask.any(axis=1)
        cols = mask.any(axis=0)
        img = img[np.ix_(rows, cols)]
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return Image.fromarray(img_resized)


def preprocess_tensor(pil_img: Image.Image) -> torch.Tensor:
    """ImageNet normalizacija bez augmentacije."""
    img = np.array(pil_img).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(DEVICE)


def overlay_gradcam(pil_img: Image.Image, cam: np.ndarray, alpha: float) -> Image.Image:
    """Spaja originalnu 512x512 sliku sa Grad-CAM heatmapom."""
    base = np.array(pil_img).astype(np.float32) / 255.0
    heatmap = plt.colormaps["jet"](cam)[..., :3]
    blended = (1.0 - alpha) * base + alpha * heatmap
    blended = np.clip(blended * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


@st.cache_resource
def load_ensemble(paths):
    """Učitava ansambl EfficientNet-B0 modela (3 seed-a)."""
    models = []
    errors = []
    for p in paths:
        if not os.path.exists(p):
            errors.append(f"Nije pronađen: {p}")
            continue
        try:
            model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=5)
            ckpt = torch.load(p, map_location=DEVICE, weights_only=False)
            state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            model.load_state_dict(state_dict)
            model.to(DEVICE).eval()
            models.append(model)
        except Exception as e:
            errors.append(f"Greška kod {p}: {e}")
    return models, errors


def compute_ensemble_and_gradcam(models, x: torch.Tensor, use_temp: bool):
    """Računa prosječne vjerovatnoće i prosječnu Grad-CAM mapu preko svih seed-ova."""
    probs_list, cams_list = [], []

    for model in models:
        activations, gradients = {}, {}

        def fwd_hook(_, __, output):
            activations["value"] = output

        def bwd_hook(_, grad_in, grad_out):
            gradients["value"] = grad_out[0]

        h_fwd = model.conv_head.register_forward_hook(fwd_hook)
        h_bwd = model.conv_head.register_full_backward_hook(bwd_hook)

        model.zero_grad()
        logits = model(x)
        if use_temp:
            logits = logits / TEMPERATURE
        probs = F.softmax(logits, dim=1)
        pred_cls = int(torch.argmax(probs, dim=1).item())
        logits[0, pred_cls].backward()

        act = activations["value"][0]
        grad = gradients["value"][0]
        weights = grad.mean(dim=(1, 2))
        cam = F.relu((weights[:, None, None] * act).sum(dim=0)).detach().cpu().numpy()
        cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())

        probs_list.append(probs.detach().cpu().numpy()[0])
        cams_list.append(cam)
        h_fwd.remove()
        h_bwd.remove()

    return np.mean(probs_list, axis=0), np.mean(cams_list, axis=0)


# ==========================================
# ZAGLAVLJE
# ==========================================
st.markdown(
    '<div class="main-title"><span class="brand-dark">fove</span><span class="brand-accent">lum</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">EfficientNet-B0 ansambl (3 seed-a, 512 × 512) &nbsp;·&nbsp; Trenirano na DDR skupu &nbsp;·&nbsp; Evaluirano na Messidor-2</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="disclaimer-box">Istraživački prototip razvijen u okviru predmeta '
    '<i>Metode i primjena vještačke inteligencije</i> (ETF Sarajevo). '
    'Ne predstavlja medicinski uređaj niti zamjenu za pregled oftalmologa.</div>',
    unsafe_allow_html=True,
)

models, load_errors = load_ensemble(CHECKPOINT_PATHS)
if load_errors:
    with st.expander("Detalji o učitavanju checkpointa"):
        for err in load_errors:
            st.write(f"- {err}")

if len(models) == 0:
    st.error("Nijedan checkpoint nije učitan. Pokreni aplikaciju iz glavnog foldera `fundus-dr-detection`.")
    st.stop()

# ==========================================
# SIDEBAR – KONTROLE
# ==========================================
with st.sidebar:
    st.markdown('<div class="sidebar-title">Kalibracija</div>', unsafe_allow_html=True)
    use_temp = st.toggle(
        f"Temperature Scaling (T = {TEMPERATURE})",
        value=True,
        help="Smanjuje pretjeranu samouvjerenost mreže (ECE na Messidor-2 pada sa 0,143 na 0,069).",
    )

    st.markdown("---")
    st.markdown('<div class="sidebar-title">Prag za Referable DR (klase 2–4)</div>', unsafe_allow_html=True)
    col_b1, col_b2 = st.columns(2)
    if "threshold" not in st.session_state:
        st.session_state.threshold = YOUDEN_THRESHOLD
    if col_b1.button("Youden 0,385", use_container_width=True):
        st.session_state.threshold = YOUDEN_THRESHOLD
    if col_b2.button("Ref. 0,500", use_container_width=True):
        st.session_state.threshold = 0.500

    threshold = st.slider(
        "Prag odlučivanja (t)",
        min_value=0.05,
        max_value=0.95,
        value=float(st.session_state.threshold),
        step=0.005,
        format="%.3f",
    )
    st.session_state.threshold = threshold

    st.markdown("---")
    st.markdown('<div class="sidebar-title">Vizuelizacija</div>', unsafe_allow_html=True)
    cam_alpha = st.slider(
        "Intenzitet Grad-CAM sloja",
        min_value=0.0,
        max_value=1.0,
        value=0.45,
        step=0.05,
    )

    st.markdown("---")
    st.markdown(
        f"""
        <div class="sidebar-stats">
            <div style="font-weight:700;color:#111827;margin-bottom:0.35rem;">Messidor-2 (1.744 slike)</div>
            <div class="sidebar-stats-row"><span>QWK ansambla</span><b>0,727</b></div>
            <div class="sidebar-stats-row"><span>ROC-AUC (referable)</span><b>0,925</b></div>
            <div class="sidebar-stats-row"><span>Osjetljivost (t=0,385)</span><b>0,812</b></div>
            <div class="sidebar-stats-row"><span>Specifičnost (t=0,385)</span><b>0,901</b></div>
            <div style="border-top:1px solid #EAEAEA;margin-top:0.5rem;padding-top:0.4rem;color:#6B7280;font-size:0.76rem;">
                Modeli: {len(models)}/3 &nbsp;·&nbsp; Uređaj: {DEVICE_LABEL}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==========================================
# IZBOR SLIKE
# ==========================================
source_mode = st.radio(
    "Izvor slike",
    [
        "Učitaj fundus sliku",
        "OCT primjeri (Svjetlost)",
        "Grad-CAM arhiva (izvještaj)",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

raw_img = None
sample_note = None

if source_mode == "Učitaj fundus sliku":
    uploaded = st.file_uploader(
        "Prevucite ili odaberite fundus fotografiju (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
    )
    if uploaded is not None:
        raw_img = Image.open(uploaded)

elif source_mode == "OCT primjeri (Svjetlost)":
    oct_files = sorted(
        glob.glob("data/oct_crops/*.png")
        + glob.glob("data/oct_crops/*.jpg")
        + glob.glob("data/oct_crops/*.jpeg")
    )
    if not oct_files:
        st.warning("U folderu `data/oct_crops/` nisu pronađene slike.")
    else:
        chosen_oct = st.selectbox(
            "Odaberi OCT prikaz:",
            oct_files,
            format_func=lambda p: os.path.basename(p),
        )
        raw_img = Image.open(chosen_oct)
        sample_note = (
            "Pogrešan modalitet (3D OCT ispis, a ne fundus fotografija). "
            "Služi za ilustraciju promjene domene — predikcije na ovim slikama nemaju kliničko značenje."
        )

else:
    gradcam_files = sorted(
        glob.glob("results_gradcam_8/**/*.png", recursive=True)
        + glob.glob("results_gradcam_8/**/*.jpg", recursive=True)
        + glob.glob("results_gradcam/**/*.png", recursive=True)
        + glob.glob("results_gradcam/**/*.jpg", recursive=True)
    )
    if not gradcam_files:
        st.warning("Nema pronađenih slika u `results_gradcam_8/` ni `results_gradcam/`.")
    else:
        chosen_gc = st.selectbox(
            "Odaberi vizualizaciju iz izvještaja:",
            gradcam_files,
        )
        st.image(chosen_gc, caption=chosen_gc, use_container_width=True)

# ==========================================
# INFERENCIJA I PRIKAZ REZULTATA
# ==========================================
if raw_img is not None:
    if sample_note:
        st.markdown(f'<div class="sample-note">{sample_note}</div>', unsafe_allow_html=True)

    with st.spinner("Izračunavanje predikcije i prosječne Grad-CAM mape..."):
        img_512 = crop_black_borders(raw_img)
        x = preprocess_tensor(img_512)
        probs, cam = compute_ensemble_and_gradcam(models, x, use_temp=use_temp)

    pred_class = int(np.argmax(probs))
    p_referable = float(np.sum(probs[2:]))
    is_referable = p_referable >= threshold

    col_img, col_res = st.columns([1.12, 1], gap="large")

    with col_img:
        st.markdown("##### Fundus slika i Grad-CAM")
        overlay = overlay_gradcam(img_512, cam, alpha=cam_alpha)
        st.image(
            overlay,
            caption=f"Cropovano na 512 × 512 px · Grad-CAM intenzitet {cam_alpha:.2f}",
            use_container_width=True,
        )

    with col_res:
        st.markdown("##### Procjena modela")

        if is_referable:
            st.markdown(
                f"""
                <div class="status-card status-referable">
                    <div class="status-eyebrow">Skrining odluka</div>
                    <div class="status-headline">Referable DR — preporučen pregled</div>
                    <div class="status-detail">P(klase 2–4) = {p_referable*100:.1f}% &nbsp;≥&nbsp; prag t = {threshold:.3f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="status-card status-safe">
                    <div class="status-eyebrow">Skrining odluka</div>
                    <div class="status-headline">Nije referable (klase 0–1)</div>
                    <div class="status-detail">P(klase 2–4) = {p_referable*100:.1f}% &nbsp;&lt;&nbsp; prag t = {threshold:.3f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        mode_label = "Kalibrirano (T=1,525)" if use_temp else "Nekalibrirano"
        st.markdown(
            f"""
            <div class="metric-row">
                <div class="metric-card">
                    <div class="metric-label">Predviđeni stadij</div>
                    <div class="metric-value">Klasa {pred_class}</div>
                    <div class="metric-sub">{CLASS_NAMES[pred_class].split("—")[1].strip()}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Pouzdanost</div>
                    <div class="metric-value">{probs[pred_class]*100:.1f}%</div>
                    <div class="metric-sub">{mode_label}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        fig, ax = plt.subplots(figsize=(6, 3.0))
        colors = ["#2E7D4F", "#6FA84F", "#D99B26", "#E06324", "#A62626"]
        y_pos = np.arange(len(CLASS_NAMES))
        bars = ax.barh(y_pos, probs * 100.0, color=colors, height=0.62)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(CLASS_NAMES, fontsize=9, color="#374151")
        ax.invert_yaxis()
        ax.set_xlim(0, 108)
        ax.set_xlabel("Vjerovatnoća (%)", fontsize=8.5, color="#6B7280")
        ax.tick_params(axis="x", labelsize=8, colors="#6B7280")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#E5E7EB")
        ax.spines["bottom"].set_color("#E5E7EB")
        ax.xaxis.grid(True, linestyle="--", alpha=0.4, color="#D1D5DB")
        ax.set_axisbelow(True)

        for bar, p in zip(bars, probs):
            ax.text(
                bar.get_width() + 1.5,
                bar.get_y() + bar.get_height() / 2,
                f"{p*100:.1f}%",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#1F2937",
            )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Napomene za tumačenje rezultata"):
        st.write(
            "- **Granica 1 vs. 2 je najkritičnija:** u evaluaciji na Messidor-2 skupu gotovo svi propušteni "
            "*referable* slučajevi bili su umjerena retinopatija (klasa 2) predviđena kao blaga ili zdrava (klase 0–1).\n"
            "- **Temperature Scaling** ne mijenja predviđenu klasu niti QWK, ali smanjuje pretjerano visoke vjerovatnoće "
            "na realnije vrijednosti (ECE na Messidor-2 pada sa 0,143 na 0,069)."
        )

# ==========================================
# FOOTER – TIM I MENTORI
# ==========================================
st.markdown(
    """
    <div class="app-footer">
        <div><b>Tim:</b> Naida Hasović · Lana Malinov · Emir Memić · Alem Memić</div>
        <div><b>Predmetni profesori:</b> Doc. dr Kenan Šehić · Vanr. prof. dr Amra Delić Halilović</div>
        <div>ETF Sarajevo · 2026/2027</div>
    </div>
    """,
    unsafe_allow_html=True,
)