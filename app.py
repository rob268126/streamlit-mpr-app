"""
MPR 3D Medical Image Viewer + AI Anomaly Detection
Streamlit App - Graduate Thesis Tool
"""

import gc
import os
import tempfile
import warnings

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

from models import GradCAM3D, MPR_ResNet18_3D
from model_loader import load_model, DEFAULT_WEIGHT_PATH
from preprocessing import load_nifti, normalize_ct, resize_volume
from tta import advanced_mpr_tta
from visualization import (
    plot_3d_volume,
    plot_mpr_interactive_slice,
    plot_mpr_slices,
    plot_tta_rotation_results,
    rotate_volume_and_cam,
)

warnings.filterwarnings("ignore")

######################################################
# Page config + CSS
######################################################
st.set_page_config(
    page_title="MPR 3D Viewer · AI Anomaly Detection",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .main { background-color: #0e1117; }
    .stSlider label { color: #e0e0e0 !important; font-size: 13px; }
    .metric-box {
        background: #1c1f2b; border-radius: 10px; padding: 12px 18px;
        border-left: 4px solid #4fa3e0; margin-bottom: 10px;
    }
    .metric-box h4 { color: #8ab4f8; margin: 0; font-size: 13px; }
    .metric-box p  { color: #fff; margin: 0; font-size: 22px; font-weight: bold; }
    .warn-box {
        background: #2b1d0e; border-radius: 8px; padding: 10px 14px;
        border-left: 4px solid #f0a500; font-size: 13px; color: #f0a500;
    }
    div[data-testid="stExpander"] { background: #1a1d2b; border-radius: 8px; }
</style>
""",
    unsafe_allow_html=True,
)

######################################################
# Sidebar
######################################################
with st.sidebar:
    st.markdown("## MPR Viewer + AI")
    st.markdown("---")

    st.markdown("### 1. Upload NIfTI file")
    uploaded_nii = st.file_uploader("CT/MRI volume (.nii / .nii.gz)", type=["nii", "gz"])

    st.markdown("### 2. Load Model Weights")
    uploaded_weights = st.file_uploader("Model weights (.pth)", type=["pth"])

    st.markdown("### Settings")
    target_size = st.selectbox("Patch size (resize to)", [64, 96, 128], index=1)
    hu_min = st.slider("HU min (clip)", -1000, 0, -200)
    hu_max = st.slider("HU max (clip)", 200, 2000, 800)
    cam_alpha = st.slider("Heatmap opacity", 0.1, 0.9, 0.45)
    cam_thresh = st.slider("Anomaly threshold (3D)", 0.1, 0.9, 0.5, step=0.05)
    use_advanced_tta = st.checkbox("Advanced MPR TTA (8 góc xoay)", value=True)
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    st.info(f"Device: **{device_str.upper()}**")

    st.markdown("---")
    st.markdown(
        """
    <small style='color:#666'>
    Ý tưởng: <br>
    3D CT Coronary Artery<br>
    Grad-CAM highlight vùng bất thường<br>
    MPR TTA mô phỏng cách bác sĩ xoay phim
    </small>
    """,
        unsafe_allow_html=True,
    )

######################################################
# Main
######################################################
st.markdown("# MPR 3D Viewer AI Anomaly Detection")
st.markdown("Xem phim CT/MRI 3D / Load model AI "
            "=> Tô màu vùng bất thường theo phong cách Bác sĩ đọc phim MPR")
st.markdown("---")

# Session state 
if "vol" not in st.session_state:
    st.session_state.vol = None
    st.session_state.vol_raw_shape = None
    st.session_state.spacing = None
    st.session_state.model_loaded = False
    st.session_state.cam = None
    st.session_state.pred_prob = None
    st.session_state.tta_probs = None
    st.session_state.tta_angles = None
    st.session_state.model = None
    st.session_state.weight_source = "none"

DEVICE = torch.device(device_str)

# Load Volume
if uploaded_nii is not None:
    with st.spinner("Đang load volume NIfTI..."):
        vol_raw, spacing = load_nifti(uploaded_nii)
        st.session_state.vol_raw_shape = vol_raw.shape
        st.session_state.spacing = spacing

        vol_norm = normalize_ct(vol_raw, hu_min, hu_max)
        vol_resized = resize_volume(vol_norm, (target_size, target_size, target_size))

        # Keep resized -> clear raw + norm -> saved RAM
        st.session_state.vol = vol_resized
        del vol_raw, vol_norm
        gc.collect()

    D, H, W = st.session_state.vol_raw_shape
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="metric-box"><h4>Shape (D×H×W)</h4><p>{D}×{H}×{W}</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        sp = spacing
        st.markdown(
            f'<div class="metric-box"><h4>Voxel spacing (mm)</h4><p>{sp[0]:.2f}×{sp[1]:.2f}×{sp[2]:.2f}</p></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="metric-box"><h4>HU range</h4><p>(đã normalize)</p></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="metric-box"><h4>Resize to</h4><p>{target_size}³</p></div>',
            unsafe_allow_html=True,
        )

# Load Model
need_reload = (
    not st.session_state.model_loaded
    or (uploaded_weights is not None and st.session_state.get("weight_source") != "upload")
)

if need_reload:
    with st.spinner("Đang load model weights..."):
        model, source, success = load_model(uploaded_weights, DEVICE)

        if success:
            st.session_state.model = model
            st.session_state.model_loaded = True
            st.session_state.weight_source = source

            if source == "upload":
                st.success("Model loaded: **file upload** ")
            else:
                st.success(f"Model loaded: **default path** - \n`{DEFAULT_WEIGHT_PATH}`")
        else:
            st.session_state.model_loaded = False
            st.session_state.weight_source = "none"
            if uploaded_weights is None and not os.path.exists(DEFAULT_WEIGHT_PATH):
                st.warning(
                    f"Chưa có model weights.\n"
                    f"- Upload file `.pth` ở sidebar **hoặc**\n"
                    f"- Đặt file tại: `{DEFAULT_WEIGHT_PATH}`"
                )

# Tabs 
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "MPR Viewer (xoay phim)",
        "AI Inference + Grad-CAM",
        "Rotation TTA Analysis",
        "3D Volume View",
    ]
)

######################################################
# TAB 1: MPR Viewer
######################################################
with tab1:
    if st.session_state.vol is None:
        st.info("Upload file NIfTI ở sidebar để bắt đầu xem phim")
    else:
        vol = st.session_state.vol
        D, H, W = vol.shape
        cam = st.session_state.cam

        st.markdown("### Multi-Planar Reconstruction (MPR) — Xoay phim 3D")

        col_ctrl, col_view = st.columns([1, 3])

        with col_ctrl:
            st.markdown("**Chọn mặt phẳng xem:**")
            plane = st.radio("Plane", ["Axial (Z)", "Coronal (Y)", "Sagittal (X)"], index=0)

            max_idx = {"Axial (Z)": D - 1, "Coronal (Y)": H - 1, "Sagittal (X)": W - 1}
            mid_idx = {"Axial (Z)": D // 2, "Coronal (Y)": H // 2, "Sagittal (X)": W // 2}

            slice_idx = st.slider(
                "Slice index", 0, max_idx[plane], mid_idx[plane], key="slice_slider"
            )

            st.markdown("---")
            st.markdown("**Rotation MPR thủ công:**")
            rot_x = st.slider("Xoay trục X (°)", -90, 90, 0, 5, key="rx")
            rot_y = st.slider("Xoay trục Y (°)", -90, 90, 0, 5, key="ry")
            rot_z = st.slider("Xoay trục Z (°)", -90, 90, 0, 5, key="rz")
            show_overlay = st.checkbox("Hiện Grad-CAM overlay", value=(cam is not None))
            if st.button("Reset rotation"):
                st.rerun()

        with col_view:
            # just rotate When needed
            vol_display, cam_display = rotate_volume_and_cam(vol, cam, rot_x, rot_y, rot_z)
            cam_to_show = cam_display if show_overlay else None

            fig_slice = plot_mpr_interactive_slice(vol_display, cam_to_show, plane, slice_idx)
            st.pyplot(fig_slice, use_container_width=True)
            plt.close(fig_slice)

        st.markdown("---")
        st.markdown("### 3 mặt phẳng MPR (Axial - Coronal - Sagittal)")
        fig_mpr = plot_mpr_slices(vol_display, cam_to_show, alpha=cam_alpha)
        st.pyplot(fig_mpr, use_container_width=True)
        plt.close(fig_mpr)

        # Free rotated
        del vol_display, cam_display
        gc.collect()

######################################################
# TAB 2: AI Inference + Grad-CAM
######################################################
with tab2:
    if st.session_state.vol is None:
        st.info("Upload NIfTI file trước")
    elif not st.session_state.model_loaded:
        st.warning(
            "Chưa load được model weights.\n\n"
        )
    else:
        # Current weight 
        source = st.session_state.get("weight_source", "none")
        source_text = {
            "upload": "file upload",
            "default": f"default (`{DEFAULT_WEIGHT_PATH}`)",
        }.get(source, "unknown")
        st.caption(f"Model đang dùng: **{source_text}**")

        st.markdown("### AI Inference + Grad-CAM Anomaly Detection")

        col_run, col_info = st.columns([1, 2])
        with col_run:
            run_inference = st.button("Chạy AI Inference", type="primary", use_container_width=True)
            cam_layer = st.selectbox(
                "Grad-CAM target layer",
                ["layer4[1].conv2", "layer4[0].conv2", "layer3[1].conv2"],
            )

        with col_info:
            st.markdown(
                """
            <div class="warn-box">
            <strong>Lưu ý học thuật:</strong> Model này phân loại patch (có/không có artery),
            không phải chẩn đoán bệnh lý. Grad-CAM highlight vùng model tập trung —
            cần diễn giải cẩn thận trong bối cảnh lâm sàng.
            </div>
            """,
                unsafe_allow_html=True,
            )

        if run_inference:
            model = st.session_state.model
            vol = st.session_state.vol

            with st.spinner("Đang chạy inference + Grad-CAM..."):
                vol_tensor = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0).to(DEVICE)

                if cam_layer == "layer4[1].conv2":
                    tgt = model.backbone.layer4[1].conv2
                elif cam_layer == "layer4[0].conv2":
                    tgt = model.backbone.layer4[0].conv2
                else:
                    tgt = model.backbone.layer3[1].conv2

                cam_engine = GradCAM3D(model, tgt)
                cam_map = cam_engine(vol_tensor)
                cam_engine.remove()

                with torch.no_grad():
                    prob = torch.sigmoid(model(vol_tensor)).item()

                st.session_state.cam = cam_map.astype(np.float32)
                st.session_state.pred_prob = prob

                del vol_tensor
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

            # Display
            prob = st.session_state.pred_prob
            label = "POSITIVE (Artery detected)" if prob >= 0.5 else "NEGATIVE (No artery)"
            confidence = max(prob, 1 - prob)

            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                st.markdown(
                    f'<div class="metric-box"><h4>Prediction</h4><p>{label}</p></div>',
                    unsafe_allow_html=True,
                )
            with mc2:
                st.markdown(
                    f'<div class="metric-box"><h4>Probability</h4><p>{prob:.4f}</p></div>',
                    unsafe_allow_html=True,
                )
            with mc3:
                st.markdown(
                    f'<div class="metric-box"><h4>Confidence</h4><p>{confidence:.1%}</p></div>',
                    unsafe_allow_html=True,
                )

            st.markdown("---")
            st.markdown("### Grad-CAM Heatmap — Vùng bất thường được highlight")
            fig_cam = plot_mpr_slices(vol, cam_map, alpha=cam_alpha)
            st.pyplot(fig_cam, use_container_width=True)
            plt.close(fig_cam)

            st.success("Done Inference. Chuyển tab 'Rotation TTA' để xem phân tích xoay đa góc.")

        elif st.session_state.pred_prob is not None:
            prob = st.session_state.pred_prob
            cam_map = st.session_state.cam
            vol = st.session_state.vol
            label = "POSITIVE" if prob >= 0.5 else "NEGATIVE"
            st.markdown(f"**Kết quả gần nhất:** {label} | prob = {prob:.4f}")
            fig_cam = plot_mpr_slices(vol, cam_map, alpha=cam_alpha)
            st.pyplot(fig_cam, use_container_width=True)
            plt.close(fig_cam)

######################################################
# TAB 3: Rotation TTA Analysis
######################################################
with tab3:
    if st.session_state.vol is None or not st.session_state.model_loaded:
        st.info("Upload NIfTI + Model weights trước")
    else:
        st.markdown("### Advanced MPR Rotation TTA")
        st.markdown(
            """
        Mô phỏng bác sĩ xoay phim CT theo nhiều góc độ để tìm bất thường.
        Mỗi cột là 1 góc nhìn khác nhau — kết quả được ensemble lại.
        """
        )

        with st.expander("Cấu hình góc xoay"):
            st.markdown("Nhập các góc xoay (degree) cho 8 views:")
            angle_inputs = []
            cols_a = st.columns(4)
            default_angles = [
                (0, 0, 0),
                (90, 0, 0),
                (0, 90, 0),
                (45, 0, 0),
                (0, 45, 0),
                (30, 30, 0),
                (-30, 30, 0),
                (15, -15, 45),
            ]
            for i, (da, db, dc) in enumerate(default_angles):
                with cols_a[i % 4]:
                    st.markdown(f"**View {i+1}**")
                    ax_i = st.number_input(f"X{i+1}", -180, 180, da, 15, key=f"ax{i}")
                    ay_i = st.number_input(f"Y{i+1}", -180, 180, db, 15, key=f"ay{i}")
                    az_i = st.number_input(f"Z{i+1}", -180, 180, dc, 15, key=f"az{i}")
                    angle_inputs.append((ax_i, ay_i, az_i))

        run_tta = st.button("Chạy Advanced MPR TTA", type="primary")

        if run_tta:
            model = st.session_state.model
            vol = st.session_state.vol

            with st.spinner("Đang xoay volume theo 8 góc và inference..."):
                mean_prob, probs_arr, angles_used = advanced_mpr_tta(
                    model,
                    torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0),
                    angles_deg=angle_inputs,
                    device=str(DEVICE),
                )
                st.session_state.tta_probs = probs_arr
                st.session_state.tta_angles = angles_used
                st.session_state.pred_prob = mean_prob

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

            label = "POSITIVE" if mean_prob >= 0.5 else "NEGATIVE"
            st.markdown(f"### Kết quả ensemble: **{label}** | Mean prob = `{mean_prob:.4f}`")

            std_p = float(np.std(probs_arr))
            if std_p > 0.15:
                st.markdown(
                    f"""
                <div class="warn-box">
                Std cao ({std_p:.3f}) — Model không nhất quán giữa các góc nhìn.
                Có thể volume chứa bất thường ở hướng nhất định (oblique lesion).
                </div>
                """,
                    unsafe_allow_html=True,
                )
            else:
                st.success(f"Model nhất quán giữa các góc (std={std_p:.3f})")

            fig_tta = plot_tta_rotation_results(probs_arr, angles_used)
            st.pyplot(fig_tta, use_container_width=True)
            plt.close(fig_tta)

        elif st.session_state.tta_probs is not None:
            probs_arr = st.session_state.tta_probs
            angles_used = st.session_state.tta_angles
            mean_prob = float(np.mean(probs_arr))
            label = "POSITIVE" if mean_prob >= 0.5 else "NEGATIVE"
            st.markdown(f"### {label} | Mean prob = `{mean_prob:.4f}`")
            fig_tta = plot_tta_rotation_results(probs_arr, angles_used)
            st.pyplot(fig_tta, use_container_width=True)
            plt.close(fig_tta)

######################################################
# TAB 4: 3D Volume View
######################################################
with tab4:
    if st.session_state.vol is None:
        st.info("Upload NIfTI file để xem 3D")
    else:
        vol = st.session_state.vol
        cam = st.session_state.cam

        st.markdown("### 3D Volume Viewer (xoay tự do bằng chuột)")
        st.markdown("Kéo chuột để xoay · Scroll để zoom · Vùng đỏ-vàng = anomaly Grad-CAM")

        col3d_1, col3d_2 = st.columns([3, 1])
        with col3d_2:
            thresh_vol = st.slider("CT threshold (3D)", 0.0, 1.0, 0.3, 0.05, key="t3d_vol")
            thresh_cam = st.slider("Anomaly threshold (3D)", 0.1, 0.9, cam_thresh, 0.05, key="t3d_cam")
            downsample_3d = st.selectbox("Downsample 3D", [1, 2, 3, 4], index=1)
            st.markdown("---")
            if cam is None:
                st.info("Chạy AI Inference (tab 2) để thấy vùng bất thường 3D")
            else:
                st.success("Grad-CAM đã có - hiện màu đỏ trên 3D")

        with col3d_1:
            with st.spinner("Đang render 3D..."):
                fig_3d = plot_3d_volume(
                    vol, cam, thresh_vol, thresh_cam, downsample=downsample_3d
                )
            st.plotly_chart(fig_3d, use_container_width=True)

        if cam is not None:
            st.markdown("---")
            st.markdown("#### Anomaly Score Distribution trong volume")
            fig_hist, ax_h = plt.subplots(figsize=(8, 3), facecolor="#0e1117")
            ax_h.hist(cam.flatten(), bins=50, color="#e74c3c", alpha=0.7, edgecolor="#333")
            ax_h.axvline(thresh_cam, ls="--", color="orange", label=f"Threshold={thresh_cam}")
            ax_h.set_facecolor("#0e1117")
            ax_h.tick_params(colors="#ccc")
            ax_h.set_xlabel("CAM Score", color="#ccc")
            ax_h.set_ylabel("Voxel count", color="#ccc")
            ax_h.set_title("Grad-CAM Score Distribution", color="#8ab4f8")
            for spine in ["bottom", "left"]:
                ax_h.spines[spine].set_color("#555")
            ax_h.spines["top"].set_visible(False)
            ax_h.spines["right"].set_visible(False)
            ax_h.legend(facecolor="#1a1a2e", labelcolor="#ccc")
            fig_hist.tight_layout()
            st.pyplot(fig_hist, use_container_width=True)
            plt.close(fig_hist)

            pct_anomaly = (cam > thresh_cam).mean() * 100
            st.markdown(
                f"**Vùng bất thường chiếm:** `{pct_anomaly:.2f}%` tổng volume tại ngưỡng {thresh_cam}"
            )