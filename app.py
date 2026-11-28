import os
import json
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm

import tensorflow as tf
import keras
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

# Import CBAMBlock so M5 (mobilenet_cbam) loads cleanly
from step2_train_m4_m5 import CBAMBlock


# ==============================================================================
# 1. PAGE CONFIGURATION & MINIMAL DESIGN SYSTEM (LINEAR / VERCEL STYLE)
# ==============================================================================
st.set_page_config(
    page_title="Forest Guardian AI — Wildfire Vision Suite",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Minimal Dark Slate Custom CSS System
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* Hide default Streamlit chrome */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}
    div[data-testid="stDecoration"] {display: none;}

    /* Base Typography & Background */
    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        background-color: #0B0F14 !important;
        color: #F1F5F9 !important;
    }

    .stAppViewContainer {
        background-color: #0B0F14 !important;
    }

    /* Main Container Padding */
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    /* Minimal Card */
    .app-card {
        background: #121821;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0E141D !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    }

    .sidebar-card {
        background: #121821;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 14px 16px;
        margin-top: 10px;
        margin-bottom: 16px;
    }

    .sidebar-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 8px;
    }

    /* Clean Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #121821;
        padding: 6px;
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 20px;
    }

    .stTabs [data-baseweb="tab"] {
        height: 40px;
        border-radius: 8px;
        padding: 0 20px;
        font-weight: 500;
        font-size: 0.9rem;
        color: #94A3B8;
        border: none !important;
        background-color: transparent;
        transition: all 0.2s ease;
    }

    .stTabs [aria-selected="true"] {
        background-color: #1E293B !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
    }

    /* Verdict Alert Cards */
    .fire-verdict-box {
        background: rgba(239, 68, 68, 0.08);
        border: 1px solid rgba(239, 68, 68, 0.35);
        border-left: 4px solid #EF4444;
        border-radius: 10px;
        padding: 18px 22px;
        margin-bottom: 18px;
    }

    .fire-verdict-title {
        color: #F87171;
        font-size: 1.3rem;
        font-weight: 700;
        letter-spacing: -0.01em;
    }

    .safe-verdict-box {
        background: rgba(16, 185, 129, 0.08);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-left: 4px solid #10B981;
        border-radius: 10px;
        padding: 18px 22px;
        margin-bottom: 18px;
    }

    .safe-verdict-title {
        color: #34D399;
        font-size: 1.3rem;
        font-weight: 700;
        letter-spacing: -0.01em;
    }

    /* Metric KPI Cards */
    .metric-kpi {
        background: #121821;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 18px;
        transition: border-color 0.2s ease;
    }

    .metric-kpi:hover {
        border-color: rgba(255, 255, 255, 0.18);
    }

    .metric-kpi-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
    }

    .metric-kpi-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.1;
    }

    .metric-kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        font-weight: 500;
        margin-top: 6px;
    }

    /* Page Footer */
    .page-footer {
        text-align: center;
        color: #64748B;
        font-size: 0.78rem;
        padding: 24px 0 12px 0;
        border-top: 1px solid rgba(255, 255, 255, 0.06);
        margin-top: 40px;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# 2. HELPER FUNCTIONS, CACHING & GRAD-CAM
# ==============================================================================
@st.cache_resource
def load_cached_model(filepath):
    """Load Keras model with resource caching."""
    if not os.path.exists(filepath):
        return None
    try:
        return keras.models.load_model(filepath)
    except Exception:
        return load_model(filepath)


def load_json_metrics(filepath):
    """Load pre-computed test metrics."""
    if not os.path.exists(filepath):
        return None
    try:
        with open(filepath, "r") as f:
            return json.load(f)
    except Exception:
        return None


def load_csv_history(filepath):
    """Load epoch training history CSV logs."""
    if not os.path.exists(filepath):
        return None
    try:
        return pd.read_csv(filepath)
    except Exception:
        return None


def generate_gradcam_overlay(img_pil, model, model_id="M4"):
    """
    Generate Grad-CAM heatmap overlay for M4 (out_relu) or M5 (CBAMBlock).
    """
    raw_arr = np.array(img_pil.resize((224, 224)), dtype=np.float32)
    prep_arr = mobilenet_preprocess(raw_arr.copy())
    tensor = tf.expand_dims(prep_arr, axis=0)

    if model_id == "M4":
        base = model.get_layer("mobilenetv2_1.00_224")
        gap = model.get_layer("global_avg_pool")
        drop = model.get_layer("dropout_head")
        dense = model.get_layer("fire_output")

        with tf.GradientTape() as tape:
            feats = base(tensor, training=False)
            tape.watch(feats)
            h = gap(feats)
            h = drop(h, training=False)
            preds = dense(h)
            fire_score = 1.0 - preds
        grads = tape.gradient(fire_score, feats)
    else:  # M5
        base = model.get_layer("mobilenetv2_1.00_224")
        cbam = model.get_layer("cbam_block")
        gap = model.get_layer("global_avg_pool")
        drop = model.get_layer("dropout_head")
        dense = model.get_layer("fire_output")

        with tf.GradientTape() as tape:
            base_out = base(tensor, training=False)
            feats = cbam(base_out)
            tape.watch(feats)
            h = gap(feats)
            h = drop(h, training=False)
            preds = dense(h)
            fire_score = 1.0 - preds
        grads = tape.gradient(fire_score, feats)

    weights = tf.reduce_mean(grads, axis=(1, 2))[0]
    cam = tf.reduce_sum(tf.multiply(weights, feats[0]), axis=-1)
    cam = tf.maximum(cam, 0.0)
    max_cam = tf.reduce_max(cam)
    if max_cam > 0:
        cam = cam / max_cam
    cam_arr = cam.numpy()

    cam_resized = Image.fromarray(np.uint8(255 * cam_arr)).resize((224, 224), Image.Resampling.BILINEAR)
    cam_norm = np.array(cam_resized, dtype=np.float32) / 255.0

    cmap = matplotlib.colormaps["jet"]
    heatmap_rgb = cmap(cam_norm)[:, :, :3]
    overlay = np.clip(0.55 * (raw_arr / 255.0) + 0.45 * heatmap_rgb, 0.0, 1.0)
    return Image.fromarray(np.uint8(255 * overlay))


# ==============================================================================
# 3. MAIN APPLICATION ENGINE
# ==============================================================================
def main():
    # --------------------------------------------------------------------------
    # A. TOP HEADER & STATUS PILL
    # --------------------------------------------------------------------------
    st.markdown("""
    <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid rgba(255,255,255,0.08); padding-bottom: 16px; margin-bottom: 24px;">
        <div>
            <h1 style="font-size: 1.75rem; font-weight: 700; margin: 0; color: #FFFFFF; letter-spacing: -0.02em;">Forest Guardian AI</h1>
            <p style="font-size: 0.9rem; color: #94A3B8; margin: 4px 0 0 0;">Wildfire Image Classification & Model Benchmarking</p>
        </div>
        <div style="background: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.3); color: #10B981; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; font-weight: 600; padding: 6px 14px; border-radius: 9999px;">
            Keras 3 · TF 2.21
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # B. SIDEBAR CONTROL PANEL
    # --------------------------------------------------------------------------
    st.sidebar.markdown("### Model Selection")

    model_options = {
        "M5: MobileNetV2 + CBAM": {
            "id": "M5",
            "file": "models/m5_mobilenet_cbam_seed42.keras",
            "csv": "results/tables/m5_stage2_history_seed42.csv",
            "desc": "MobileNetV2 with CBAM (Channel and Spatial Attention) and two-stage fine-tuning",
            "preprocess": "mobilenet",
            "badge": "Highest Fire Recall (98.71% | FN=7)",
            "params": "2.67M parameters",
            "size": "25.5 MB",
            "val_threshold": 0.20,
            "supports_gradcam": True
        },
        "M4: MobileNetV2 Fine-Tuned": {
            "id": "M4",
            "file": "models/m4_mobilenet_ft_seed42.keras",
            "csv": "results/tables/m4_stage2_history_seed42.csv",
            "desc": "MobileNetV2 with top 30 layers unfrozen, trained with Adam(1e-5)",
            "preprocess": "mobilenet",
            "badge": "High Accuracy (97.96%)",
            "params": "2.26M parameters",
            "size": "20.7 MB",
            "val_threshold": 0.15,
            "supports_gradcam": True
        },
        "M3: ResNet50": {
            "id": "M3",
            "file": "resnet_model.h5",
            "csv": "resnet_history.csv",
            "desc": "50-layer residual network fine-tuned for wildfire classification",
            "preprocess": "resnet",
            "badge": "High Precision (97.96% Acc)",
            "params": "23.7M parameters",
            "size": "91.9 MB",
            "val_threshold": 0.50,
            "supports_gradcam": False
        },
        "M2: MobileNetV2 Baseline": {
            "id": "M2",
            "file": "mobilenet_model.h5",
            "csv": "mobilenet_history.csv",
            "desc": "Frozen ImageNet MobileNetV2 backbone with classification head",
            "preprocess": "mobilenet",
            "badge": "Edge Baseline (97.59% Acc)",
            "params": "2.26M parameters",
            "size": "9.0 MB",
            "val_threshold": 0.50,
            "supports_gradcam": False
        },
        "M1: Custom CNN": {
            "id": "M1",
            "file": "custom_cnn_model.h5",
            "csv": "custom_cnn_history.csv",
            "desc": "4-layer convolutional network trained from scratch as reference",
            "preprocess": "internal",
            "badge": "Scratch Baseline (93.78% Acc)",
            "params": "180K parameters",
            "size": "2.1 MB",
            "val_threshold": 0.50,
            "supports_gradcam": False
        }
    }

    selected_model_name = st.sidebar.selectbox(
        "Active Model:",
        options=list(model_options.keys()),
        index=0  # Default to M5
    )

    model_info = model_options[selected_model_name]
    model_id = model_info["id"]

    st.sidebar.markdown(f"""
    <div class="sidebar-card">
        <div class="sidebar-label">Active Architecture</div>
        <div style="font-size: 0.95rem; font-weight: 600; color: #FFFFFF; margin-bottom: 4px;">
            {selected_model_name}
        </div>
        <div style="font-size: 0.82rem; color: #94A3B8; margin-bottom: 10px; line-height: 1.4;">
            {model_info['desc']}
        </div>
        <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; color: #10B981; line-height: 1.6;">
            <div>Weights: {model_info['file']}</div>
            <div>File Size: {model_info['size']}</div>
            <div>Parameters: {model_info['params']}</div>
            <div>Highlight: {model_info['badge']}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Threshold Slider
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Decision Threshold")
    val_note = f" (Val-Tuned: {model_info['val_threshold']:.2f})" if model_info["val_threshold"] != 0.50 else ""
    decision_threshold = st.sidebar.slider(
        f"Fire Threshold (tau){val_note}:",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Samples with p_fire >= threshold are classified as Fire (1). Lowering threshold increases Fire Recall (fewer missed fires)."
    )
    st.sidebar.caption(f"Default: 0.50 | Val-Tuned: **{model_info['val_threshold']:.2f}** for {model_id}")

    # Load Model into Memory
    with st.sidebar:
        with st.spinner(f"Loading {selected_model_name}..."):
            try:
                model = load_cached_model(model_info["file"])
            except Exception as e:
                st.error(f"Error loading model: {str(e)}")
                model = None

        if model is not None:
            st.success(f"Loaded {model_id} successfully")
        else:
            st.error(f"Model file `{model_info['file']}` not found.")

    # --------------------------------------------------------------------------
    # C. TABS NAVIGATION (4 CLEAN SHORT TITLES)
    # --------------------------------------------------------------------------
    tab1, tab2, tab3, tab4 = st.tabs([
        "Predict",
        "Model Metrics",
        "Benchmarks",
        "Architecture"
    ])

    # ==========================================================================
    # TAB 1: PREDICT (SMOOTH UPLOAD-TO-PREDICTION WORKFLOW)
    # ==========================================================================
    with tab1:
        sample_fire_1 = "processed_data/test/Fire/F_1004.jpg"
        sample_fire_2 = "processed_data/test/Fire/F_1023.jpg"
        sample_nf_1 = "processed_data/test/Non-Fire/NF_1011.jpg"
        sample_nf_2 = "processed_data/test/Non-Fire/NF_1746.jpg"

        col_input, col_output = st.columns([1, 1], gap="large")

        with col_input:
            st.markdown('<div class="app-card">', unsafe_allow_html=True)
            st.markdown('<h4 style="margin: 0 0 14px 0; font-size: 1.1rem; color: #FFFFFF;">Image Input</h4>', unsafe_allow_html=True)

            uploaded_file = st.file_uploader(
                "Upload a forest or aerial image:",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed"
            )

            st.markdown("<p style='font-size: 0.82rem; color: #94A3B8; margin-top: 14px; margin-bottom: 6px; font-weight: 500;'>Or select an evaluation sample:</p>", unsafe_allow_html=True)

            sample_choice = st.radio(
                "Evaluation Presets:",
                options=[
                    "None (Use Upload Above)",
                    "Sample 1: Active Fire [TP] (F_1004.jpg)",
                    "Sample 2: Hidden Ember [FN Recovery in M5] (F_1023.jpg)",
                    "Sample 3: Dense Canopy [TN] (NF_1011.jpg)",
                    "Sample 4: Mountain Ridge [FP Challenge] (NF_1746.jpg)"
                ],
                index=0,
                label_visibility="collapsed"
            )

            img_input = None
            preset_gt = "Not specified"

            if uploaded_file is not None:
                try:
                    img_input = Image.open(uploaded_file).convert("RGB")
                except Exception as e:
                    st.error(f"Error loading uploaded file: {e}")
            elif sample_choice.startswith("Sample 1") and os.path.exists(sample_fire_1):
                img_input = Image.open(sample_fire_1).convert("RGB")
                preset_gt = "Fire"
            elif sample_choice.startswith("Sample 2") and os.path.exists(sample_fire_2):
                img_input = Image.open(sample_fire_2).convert("RGB")
                preset_gt = "Fire"
            elif sample_choice.startswith("Sample 3") and os.path.exists(sample_nf_1):
                img_input = Image.open(sample_nf_1).convert("RGB")
                preset_gt = "Non-Fire"
            elif sample_choice.startswith("Sample 4") and os.path.exists(sample_nf_2):
                img_input = Image.open(sample_nf_2).convert("RGB")
                preset_gt = "Non-Fire"

            st.markdown("<p style='font-size: 0.82rem; color: #94A3B8; margin-top: 14px; margin-bottom: 6px; font-weight: 500;'>Ground Truth Label (Verification):</p>", unsafe_allow_html=True)
            ground_truth = st.radio(
                "Ground Truth Label:",
                options=["Not specified", "Fire", "Non-Fire"],
                index=0 if sample_choice == "None (Use Upload Above)" else (1 if preset_gt == "Fire" else 2),
                horizontal=True,
                label_visibility="collapsed"
            )

            st.markdown('</div>', unsafe_allow_html=True)

            if img_input is not None:
                st.markdown('<div class="app-card">', unsafe_allow_html=True)
                st.markdown('<h4 style="margin: 0 0 12px 0; font-size: 1.05rem; color: #FFFFFF;">Input Image Preview</h4>', unsafe_allow_html=True)
                st.image(img_input, use_container_width=True, caption=f"Dimensions: {img_input.size[0]} × {img_input.size[1]} px")
                st.markdown('</div>', unsafe_allow_html=True)

        with col_output:
            if img_input is not None and model is not None:
                st.markdown('<div class="app-card">', unsafe_allow_html=True)
                st.markdown('<h4 style="margin: 0 0 16px 0; font-size: 1.1rem; color: #FFFFFF;">Prediction Verdict</h4>', unsafe_allow_html=True)

                try:
                    img_resized = img_input.resize((224, 224))
                    img_array = np.array(img_resized, dtype=np.float32)

                    if model_info["preprocess"] == "internal":
                        input_tensor = np.expand_dims(img_array.copy(), axis=0)
                    elif model_info["preprocess"] == "mobilenet":
                        input_tensor = np.expand_dims(mobilenet_preprocess(img_array.copy()), axis=0)
                    elif model_info["preprocess"] == "resnet":
                        input_tensor = np.expand_dims(resnet_preprocess(img_array.copy()), axis=0)

                    # Model Prediction: raw sigmoid output is P(Non-Fire)
                    p_non_fire = float(model.predict(input_tensor, verbose=0)[0][0])
                    p_fire = 1.0 - p_non_fire

                    # Threshold classification
                    if p_fire >= decision_threshold:
                        predicted_class = "Fire"
                        confidence = p_fire * 100.0
                    else:
                        predicted_class = "Non-Fire"
                        confidence = p_non_fire * 100.0

                    # Verdict Banner
                    if predicted_class == "Fire":
                        st.markdown(f"""
                        <div class="fire-verdict-box">
                            <div class="fire-verdict-title">Fire Detected</div>
                            <div style="font-size: 0.9rem; color: #FECDD3; margin-top: 6px;">
                                Wildfire probability is <strong>{p_fire * 100:.2f}%</strong> (Confidence: {confidence:.2f}%).
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="safe-verdict-box">
                            <div class="safe-verdict-title">Non-Fire</div>
                            <div style="font-size: 0.9rem; color: #A7F3D0; margin-top: 6px;">
                                Forest canopy / non-fire terrain with <strong>{p_non_fire * 100:.2f}%</strong> probability.
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    # Probabilities & Confidence Bars
                    st.markdown("<div style='font-size: 0.88rem; font-weight: 600; color: #FFFFFF; margin-bottom: 6px;'>Probabilities</div>", unsafe_allow_html=True)
                    st.markdown(f"**Fire Probability ($p_{{\\text{{fire}}}}$):** `{p_fire * 100:.2f}%`")
                    st.progress(float(p_fire))

                    st.markdown(f"**Non-Fire Probability ($p_{{\\text{{non-fire}}}}$):** `{p_non_fire * 100:.2f}%`")
                    st.progress(float(p_non_fire))

                    # Formula & Diagnostics
                    st.markdown(f"""
                    <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; background: #0E141D; border: 1px solid rgba(255,255,255,0.08); padding: 12px 14px; border-radius: 8px; color: #94A3B8; margin-top: 16px; line-height: 1.6;">
                        <div>Model: <strong>{model_id} ({model_info['badge']})</strong></div>
                        <div>Output: <code>p_non_fire = {p_non_fire:.6f}</code></div>
                        <div>Derived Score: <code>p_fire = 1.0 - p_non_fire = {p_fire:.6f}</code></div>
                        <div>Rule: <code>p_fire ({p_fire:.4f}) {'&ge;' if p_fire >= decision_threshold else '<'} tau ({decision_threshold:.2f}) &rarr; {predicted_class.upper()}</code></div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Ground truth comparison
                    if ground_truth != "Not specified":
                        st.markdown("<br>", unsafe_allow_html=True)
                        if predicted_class == ground_truth:
                            st.success(f"Verified Match: Prediction ({predicted_class}) matches ground truth ({ground_truth}).")
                        else:
                            st.warning(f"Ground Truth Variance: Prediction ({predicted_class}) differs from ground truth ({ground_truth}).")

                    # Grad-CAM Toggle (for M4 and M5)
                    st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 20px 0;'>", unsafe_allow_html=True)
                    if model_info["supports_gradcam"]:
                        show_gradcam = st.toggle("Show Grad-CAM Heatmap", value=True)
                        if show_gradcam:
                            with st.spinner(f"Computing Grad-CAM overlay for {model_id}..."):
                                overlay_img = generate_gradcam_overlay(img_input, model, model_id)

                            gc1, gc2 = st.columns(2)
                            with gc1:
                                st.image(img_input.resize((224, 224)), use_container_width=True, caption="Original Input (224×224)")
                            with gc2:
                                layer_name = "out_relu" if model_id == "M4" else "CBAMBlock"
                                st.image(overlay_img, use_container_width=True, caption=f"Grad-CAM Heatmap ({layer_name})")

                            st.markdown(f"""
                            <div style="font-size: 0.8rem; color: #94A3B8; background: #0E141D; padding: 10px 14px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.08); margin-top: 8px;">
                                Warm colored regions highlight features in <code>{layer_name}</code> driving the wildfire score (<code>p_fire = {p_fire:.3f}</code>).
                            </div>
                            """, unsafe_allow_html=True)
                    else:
                        st.info("Grad-CAM visualization is supported for M4 (MobileNetV2 FT) and M5 (MobileNetV2 + CBAM). Select M4 or M5 in the sidebar to view attention heatmaps.")

                except Exception as e:
                    st.error(f"Inference error: {str(e)}")

                st.markdown('</div>', unsafe_allow_html=True)

            elif img_input is None:
                st.markdown("""
                <div style="background: #121821; border: 1px dashed rgba(255, 255, 255, 0.15); border-radius: 12px; padding: 60px 24px; text-align: center; color: #64748B;">
                    <div style="font-weight: 600; font-size: 1.05rem; color: #CBD5E1;">Awaiting Image Input</div>
                    <div style="font-size: 0.85rem; margin-top: 6px;">Select an evaluation sample or upload an image on the left to view inference results.</div>
                </div>
                """, unsafe_allow_html=True)

    # ==========================================================================
    # TAB 2: MODEL METRICS
    # ==========================================================================
    with tab2:
        st.markdown(f"""
        <div style="margin-bottom: 18px;">
            <h3 style="margin: 0; font-size: 1.3rem; font-weight: 700; color: #FFFFFF;">Test Dataset Performance: {selected_model_name}</h3>
            <p style="color: #94A3B8; font-size: 0.88rem; margin-top: 4px;">
                Evaluated on the independent test dataset (1,077 images: 542 Fire, 535 Non-Fire).
            </p>
        </div>
        """, unsafe_allow_html=True)

        full_metrics_path = "results/tables/full_metrics_seed42.csv"
        if os.path.exists(full_metrics_path):
            fm_df = pd.read_csv(full_metrics_path)
            model_row = fm_df[fm_df["Model"].str.startswith(model_id)]
            if not model_row.empty:
                r = model_row.iloc[0]
                k1, k2, k3, k4 = st.columns(4)

                with k1:
                    st.markdown(f"""
                    <div class="metric-kpi">
                        <div class="metric-kpi-label">Overall Accuracy</div>
                        <div class="metric-kpi-value">{r['Accuracy'] * 100:.2f}%</div>
                        <div class="metric-kpi-sub">95% CI: {r['Acc_95CI']}</div>
                    </div>
                    """, unsafe_allow_html=True)

                with k2:
                    st.markdown(f"""
                    <div class="metric-kpi">
                        <div class="metric-kpi-label">Fire Recall</div>
                        <div class="metric-kpi-value" style="color: #F87171;">{r['Fire_Recall'] * 100:.2f}%</div>
                        <div class="metric-kpi-sub">95% CI: {r['Recall_95CI']}</div>
                    </div>
                    """, unsafe_allow_html=True)

                with k3:
                    st.markdown(f"""
                    <div class="metric-kpi">
                        <div class="metric-kpi-label">ROC-AUC Score</div>
                        <div class="metric-kpi-value">{r['ROC_AUC'] * 100:.2f}%</div>
                        <div class="metric-kpi-sub">PR-AUC: {r['PR_AUC'] * 100:.2f}%</div>
                    </div>
                    """, unsafe_allow_html=True)

                with k4:
                    st.markdown(f"""
                    <div class="metric-kpi">
                        <div class="metric-kpi-label">False Negatives</div>
                        <div class="metric-kpi-value" style="color: #34D399;">{r['FN']}</div>
                        <div class="metric-kpi-sub">False Positives: {r['FP']}</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                c1, c2 = st.columns([1, 1], gap="large")
                with c1:
                    st.markdown('<div class="app-card">', unsafe_allow_html=True)
                    st.markdown('<h4 style="margin: 0 0 16px 0; font-size: 1.05rem; color: #FFFFFF;">Class Metrics</h4>', unsafe_allow_html=True)
                    mc1, mc2, mc3 = st.columns(3)
                    mc1.metric("Fire Precision", f"{r['Fire_Precision'] * 100:.2f}%")
                    mc2.metric("Fire F1-Score", f"{r['Fire_F1'] * 100:.2f}%")
                    mc3.metric("Specificity", f"{r['Specificity'] * 100:.2f}%")

                    st.markdown(f"""
                    <div style="font-size: 0.82rem; color: #94A3B8; background: #0E141D; padding: 12px 14px; border-radius: 8px; margin-top: 16px; border: 1px solid rgba(255,255,255,0.08);">
                        <strong>Brier Score:</strong> <code>{r['Brier_Score']:.4f}</code> | <strong>Balanced Accuracy:</strong> <code>{r['Balanced_Accuracy'] * 100:.2f}%</code><br>
                        Lower Brier score indicates sharper probabilistic calibration.
                    </div>
                    """, unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                with c2:
                    st.markdown('<div class="app-card">', unsafe_allow_html=True)
                    st.markdown(f'<h4 style="margin: 0 0 12px 0; font-size: 1.05rem; color: #FFFFFF;">Confusion Matrix ({model_id})</h4>', unsafe_allow_html=True)
                    tp = 542 - int(r['FN'])
                    fn = int(r['FN'])
                    fp = int(r['FP'])
                    tn = 535 - fp
                    st.markdown(f"""
                    <table style="width: 100%; border-collapse: separate; border-spacing: 6px; font-family: 'JetBrains Mono', monospace; text-align: center;">
                        <tr>
                            <th style="color: #94A3B8; font-size: 0.78rem;">Actual \\ Pred</th>
                            <th style="color: #F87171; font-size: 0.78rem;">Predicted FIRE</th>
                            <th style="color: #34D399; font-size: 0.78rem;">Predicted NON-FIRE</th>
                        </tr>
                        <tr>
                            <td style="color: #CBD5E1; font-weight: 600; font-size: 0.8rem;">Actual FIRE (542)</td>
                            <td style="background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 6px; padding: 12px;">
                                <div style="font-size: 1.2rem; font-weight: 700; color: #34D399;">{tp}</div>
                                <div style="font-size: 0.7rem; color: #A7F3D0;">True Positive (TP)</div>
                            </td>
                            <td style="background: rgba(239, 68, 68, 0.12); border: 1px solid rgba(239, 68, 68, 0.3); border-radius: 6px; padding: 12px;">
                                <div style="font-size: 1.2rem; font-weight: 700; color: #F87171;">{fn}</div>
                                <div style="font-size: 0.7rem; color: #FECDD3;">False Negative (FN)</div>
                            </td>
                        </tr>
                        <tr>
                            <td style="color: #CBD5E1; font-weight: 600; font-size: 0.8rem;">Actual NON-FIRE (535)</td>
                            <td style="background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.3); border-radius: 6px; padding: 12px;">
                                <div style="font-size: 1.2rem; font-weight: 700; color: #FBBF24;">{fp}</div>
                                <div style="font-size: 0.7rem; color: #FEF08A;">False Positive (FP)</div>
                            </td>
                            <td style="background: rgba(59, 130, 246, 0.12); border: 1px solid rgba(59, 130, 246, 0.3); border-radius: 6px; padding: 12px;">
                                <div style="font-size: 1.2rem; font-weight: 700; color: #60A5FA;">{tn}</div>
                                <div style="font-size: 0.7rem; color: #BFDBFE;">True Negative (TN)</div>
                            </td>
                        </tr>
                    </table>
                    """, unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)

        # Training history curves if available
        csv_data = load_csv_history(model_info["csv"])
        if csv_data is not None:
            st.markdown('<div class="app-card">', unsafe_allow_html=True)
            st.markdown(f'<h4 style="margin: 0 0 16px 0; font-size: 1.05rem; color: #FFFFFF;">Training & Validation History ({model_id})</h4>', unsafe_allow_html=True)
            ch1, ch2 = st.columns([1, 1], gap="large")
            with ch1:
                st.markdown("<p style='font-size: 0.85rem; color: #CBD5E1; font-weight: 500;'>Accuracy</p>", unsafe_allow_html=True)
                acc_df = csv_data[['epoch', 'accuracy', 'val_accuracy']].set_index('epoch')
                acc_df.columns = ['Train Accuracy', 'Validation Accuracy']
                st.line_chart(acc_df)
            with ch2:
                st.markdown("<p style='font-size: 0.85rem; color: #CBD5E1; font-weight: 500;'>Loss</p>", unsafe_allow_html=True)
                loss_df = csv_data[['epoch', 'loss', 'val_loss']].set_index('epoch')
                loss_df.columns = ['Train Loss', 'Validation Loss']
                st.line_chart(loss_df)
            st.markdown('</div>', unsafe_allow_html=True)

    # ==========================================================================
    # TAB 3: BENCHMARKS
    # ==========================================================================
    with tab3:
        st.markdown("""
        <div style="margin-bottom: 18px;">
            <h3 style="margin: 0; font-size: 1.3rem; font-weight: 700; color: #FFFFFF;">Model Benchmarks & Statistical Tests</h3>
            <p style="color: #94A3B8; font-size: 0.88rem; margin-top: 4px;">
                Empirical comparison of M1 through M5 across discrimination metrics, edge latency, and significance tests.
            </p>
        </div>
        """, unsafe_allow_html=True)

        # 1. Full Metrics Table
        st.markdown('<div class="app-card">', unsafe_allow_html=True)
        st.markdown('<h4 style="margin: 0 0 14px 0; font-size: 1.05rem; color: #FFFFFF;">1. Test Set Leaderboard (M1–M5)</h4>', unsafe_allow_html=True)
        fm_path = "results/tables/full_metrics_seed42.csv"
        if os.path.exists(fm_path):
            fm_df = pd.read_csv(fm_path)
            display_cols = ["Model", "Accuracy", "Fire_Precision", "Fire_Recall", "Fire_F1", "Specificity", "ROC_AUC", "PR_AUC", "FN", "FP"]
            st.dataframe(
                fm_df[display_cols].style.highlight_max(subset=["Accuracy", "Fire_Recall", "ROC_AUC", "PR_AUC"], color="rgba(16, 185, 129, 0.25)"),
                use_container_width=True,
                hide_index=True
            )
        st.markdown("""
        <div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 8px; padding: 12px 14px; color: #34D399; font-size: 0.82rem; margin-top: 12px;">
            <strong>Optimal Fire Recall:</strong> <strong>M5 (MobileNetV2 + CBAM)</strong> achieves the highest Fire Recall (<strong>98.71%</strong>) and reduces False Negatives from 13 down to 7.
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # 2. Side-by-side ROC & PR Curves
        st.markdown('<div class="app-card">', unsafe_allow_html=True)
        st.markdown('<h4 style="margin: 0 0 14px 0; font-size: 1.05rem; color: #FFFFFF;">2. ROC and Precision-Recall Curves</h4>', unsafe_allow_html=True)
        roc_pr_img = "results/graphs/roc_pr_curves.png"
        if os.path.exists(roc_pr_img):
            st.image(roc_pr_img, use_container_width=True, caption="Discriminative power and precision-recall dynamics across all 5 architectures.")
        st.markdown('</div>', unsafe_allow_html=True)

        # 3. Threshold Analysis
        st.markdown('<div class="app-card">', unsafe_allow_html=True)
        st.markdown('<h4 style="margin: 0 0 14px 0; font-size: 1.05rem; color: #FFFFFF;">3. Operational Threshold Sweep (Validation-Tuned)</h4>', unsafe_allow_html=True)
        th_curve_img = "results/graphs/threshold_curve.png"
        if os.path.exists(th_curve_img):
            st.image(th_curve_img, use_container_width=True, caption="Validation set threshold sweeping targeting False Alarm Rate (FAR) &le; 0.05.")

        th_csv = "results/tables/threshold_analysis.csv"
        if os.path.exists(th_csv):
            th_df = pd.read_csv(th_csv)
            opt_eval = th_df[th_df["Split"] == "TEST_OPTIMAL_EVAL"]
            st.markdown("<p style='font-size: 0.85rem; color: #CBD5E1; font-weight: 500; margin-top: 14px;'>Test Set Evaluation at Validation-Selected Thresholds:</p>", unsafe_allow_html=True)
            st.dataframe(opt_eval, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # 4. Statistical Tests
        st.markdown('<div class="app-card">', unsafe_allow_html=True)
        st.markdown('<h4 style="margin: 0 0 14px 0; font-size: 1.05rem; color: #FFFFFF;">4. Statistical Significance Tests</h4>', unsafe_allow_html=True)
        stat_csv = "results/tables/statistical_tests.csv"
        if os.path.exists(stat_csv):
            stat_df = pd.read_csv(stat_csv)
            st.dataframe(stat_df, use_container_width=True, hide_index=True)
            st.markdown("""
            <div style="font-size: 0.8rem; color: #94A3B8; background: #0E141D; padding: 12px 14px; border-radius: 8px; margin-top: 12px; border: 1px solid rgba(255,255,255,0.08); line-height: 1.5;">
                • <strong>McNemar's Test:</strong> Paired discordance on test classifications (exact binomial when discordant pairs &lt; 25; continuity-corrected chi-squared otherwise).<br>
                • <strong>2,000-Resample Paired Bootstrap:</strong> Empirical 95% confidence intervals and two-sided p-values for ROC-AUC differences.
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # 5. Efficiency Benchmark
        st.markdown('<div class="app-card">', unsafe_allow_html=True)
        st.markdown('<h4 style="margin: 0 0 14px 0; font-size: 1.05rem; color: #FFFFFF;">5. CPU Latency and Resource Efficiency</h4>', unsafe_allow_html=True)
        eff_img = "results/graphs/efficiency_vs_recall.png"
        if os.path.exists(eff_img):
            st.image(eff_img, use_container_width=True, caption="Inference latency vs. Fire Recall trade-off on standard CPU hardware.")

        eff_csv = "results/tables/efficiency_benchmark.csv"
        if os.path.exists(eff_csv):
            eff_df = pd.read_csv(eff_csv)
            st.dataframe(eff_df, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # 6. Grad-CAM Comparison Showcase
        st.markdown('<div class="app-card">', unsafe_allow_html=True)
        st.markdown('<h4 style="margin: 0 0 14px 0; font-size: 1.05rem; color: #FFFFFF;">6. Grad-CAM Comparison: M4 vs. M5</h4>', unsafe_allow_html=True)
        gradcam_img = "results/graphs/gradcam_m4_vs_m5.png"
        if os.path.exists(gradcam_img):
            st.image(gradcam_img, use_container_width=True, caption="Visual explanation comparison across True Positive, True Negative, False Positive, and False Negative recovery cases.")
        st.markdown('</div>', unsafe_allow_html=True)

    # ==========================================================================
    # TAB 4: ARCHITECTURE
    # ==========================================================================
    with tab4:
        st.markdown("""
        <div style="margin-bottom: 18px;">
            <h3 style="margin: 0; font-size: 1.3rem; font-weight: 700; color: #FFFFFF;">System Architecture & Reproducibility</h3>
            <p style="color: #94A3B8; font-size: 0.88rem; margin-top: 4px;">
                Technical specifications, dataset partition statistics, and execution instructions.
            </p>
        </div>
        """, unsafe_allow_html=True)

        d1, d2 = st.columns([1, 1], gap="large")

        with d1:
            st.markdown('<div class="app-card">', unsafe_allow_html=True)
            st.markdown('<h4 style="margin: 0 0 14px 0; font-size: 1.05rem; color: #FFFFFF;">Dataset Protocol</h4>', unsafe_allow_html=True)
            st.markdown("""
            - **Source Dataset:** `Forest-Fire-Cleaned-dataV2`
            - **Deduplication:** SHA-256 exact matching and Perceptual Hash (`imagehash.phash`) near-duplicate scanning (Hamming distance &le; 6).
            - **Total Cleaned Images:** 5,720 JPEG images
              - **Train:** 4,097 (1,924 Fire, 2,173 Non-Fire)
              - **Val:** 546 (280 Fire, 266 Non-Fire)
              - **Test:** 1,077 (542 Fire, 535 Non-Fire)
            - **Resolution Range:** 148 × 100 px up to 5,820 × 3,880 px (standardized to 224 × 224 RGB).
            - **Class Imbalance Handling:** Dynamic inverse class weighting derived strictly from training split ($W_0=1.0647$, $W_1=0.9427$).
            """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with d2:
            st.markdown('<div class="app-card">', unsafe_allow_html=True)
            st.markdown('<h4 style="margin: 0 0 14px 0; font-size: 1.05rem; color: #FFFFFF;">Execution Order</h4>', unsafe_allow_html=True)
            st.markdown("""
            ```bash
            # Step 1: pHash audit & baseline predictions export
            python step1_data_and_baselines.py

            # Step 2: Sequential two-stage training of M4 & M5
            python step2_train_m4_m5.py --seed 42

            # Step 3: Statistical evaluation, thresholds & Grad-CAM
            python step3_eval_stats_gradcam.py

            # Step 4: Launch web application
            streamlit run app.py
            ```
            - **Environment:** Python 3.13.14 | TensorFlow 2.21.0 | Keras 3.15.1
            - **CBAM Module:** Custom serializable Keras 3 layer using `keras.ops`.
            """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # D. FOOTER
    # --------------------------------------------------------------------------
    st.markdown("""
    <div class="page-footer">
        Forest Guardian AI is an academic evaluation suite operating in offline inference mode. Not connected to emergency telemetry dispatch systems.
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
