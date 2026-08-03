from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from scipy.ndimage import rotate as scipy_rotate


def plot_mpr_slices(
    vol: np.ndarray,
    cam: Optional[np.ndarray] = None,
    alpha: float = 0.45,
    cmap_overlay: str = "jet",
):
    D, H, W = vol.shape
    slices_data = [
        (vol[D // 2], cam[D // 2] if cam is not None else None, "Axial (Z)"),
        (vol[:, H // 2, :], cam[:, H // 2, :] if cam is not None else None, "Coronal (Y)"),
        (vol[:, :, W // 2], cam[:, :, W // 2] if cam is not None else None, "Sagittal (X)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#0e1117")
    for ax, (img_sl, heat_sl, name) in zip(axes, slices_data):
        ax.imshow(img_sl, cmap="gray", aspect="auto")
        if heat_sl is not None:
            ax.imshow(heat_sl, cmap=cmap_overlay, alpha=alpha, aspect="auto", vmin=0, vmax=1)
        ax.set_title(name, color="#8ab4f8", fontsize=13, fontweight="bold")
        ax.axis("off")
        ax.set_facecolor("#0e1117")
    fig.tight_layout(pad=1.0)
    return fig


def plot_mpr_interactive_slice(
    vol: np.ndarray,
    cam: Optional[np.ndarray],
    plane: str,
    slice_idx: int,
):
    D, H, W = vol.shape
    if plane == "Axial (Z)":
        img_sl = vol[slice_idx]
        heat_sl = cam[slice_idx] if cam is not None else None
    elif plane == "Coronal (Y)":
        img_sl = vol[:, slice_idx, :]
        heat_sl = cam[:, slice_idx, :] if cam is not None else None
    else:
        img_sl = vol[:, :, slice_idx]
        heat_sl = cam[:, :, slice_idx] if cam is not None else None

    fig, ax = plt.subplots(figsize=(6, 6), facecolor="#0e1117")
    ax.imshow(img_sl, cmap="gray", aspect="equal")
    if heat_sl is not None:
        ax.imshow(heat_sl, cmap="jet", alpha=0.45, aspect="equal", vmin=0, vmax=1)
    ax.set_facecolor("#0e1117")
    ax.axis("off")
    fig.tight_layout(pad=0.5)
    return fig


def plot_3d_volume(
    vol: np.ndarray,
    cam: Optional[np.ndarray] = None,
    threshold_vol: float = 0.3,
    threshold_cam: float = 0.5,
    downsample: int = 2,  # ← quan trọng để giảm RAM
):
    """Downsample trước khi render 3D → tiết kiệm rất nhiều memory."""
    if downsample > 1:
        vol = vol[::downsample, ::downsample, ::downsample]
        if cam is not None:
            cam = cam[::downsample, ::downsample, ::downsample]

    D, H, W = vol.shape
    X, Y, Z = np.mgrid[0:D, 0:H, 0:W]

    traces = [
        go.Volume(
            x=X.flatten(),
            y=Y.flatten(),
            z=Z.flatten(),
            value=vol.flatten(),
            isomin=threshold_vol,
            isomax=1.0,
            opacity=0.08,
            surface_count=4,  # giảm từ 5 → 4
            colorscale="Greys",
            showscale=False,
            name="CT Volume",
        )
    ]

    if cam is not None:
        mask = cam > threshold_cam
        if mask.any():
            traces.append(
                go.Volume(
                    x=X[mask],
                    y=Y[mask],
                    z=Z[mask],
                    value=cam[mask],
                    isomin=threshold_cam,
                    isomax=1.0,
                    opacity=0.55,
                    surface_count=6,
                    colorscale="Jet",
                    showscale=True,
                    colorbar=dict(title="Anomaly Score", x=1.02),
                    name="Anomaly Region",
                )
            )

    fig = go.Figure(data=traces)
    fig.update_layout(
        scene=dict(
            xaxis=dict(showticklabels=False, title="D"),
            yaxis=dict(showticklabels=False, title="H"),
            zaxis=dict(showticklabels=False, title="W"),
            bgcolor="#0e1117",
            aspectmode="data",
        ),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        margin=dict(l=0, r=0, t=30, b=0),
        height=500,
        title=dict(text="3D Volume View + Anomaly Overlay", font=dict(color="#8ab4f8", size=14)),
    )
    return fig


def plot_tta_rotation_results(probs: np.ndarray, angles_deg):
    labels = [f"ax{a[0]}°\nay{a[1]}°\naz{a[2]}°" for a in angles_deg]
    colors = ["#e74c3c" if p >= 0.5 else "#3498db" for p in probs]

    fig, ax = plt.subplots(figsize=(10, 4), facecolor="#0e1117")
    bars = ax.bar(range(len(probs)), probs, color=colors, edgecolor="#333", width=0.6)
    ax.axhline(0.5, ls="--", color="orange", lw=1.5, label="Decision threshold 0.5")
    ax.set_xticks(range(len(probs)))
    ax.set_xticklabels(labels, color="#ccc", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Anomaly Probability", color="#ccc")
    ax.set_title("MPR Rotation TTA — Probability per View Angle", color="#8ab4f8", fontweight="bold")
    ax.set_facecolor("#0e1117")
    ax.tick_params(colors="#ccc")
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color("#555")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(facecolor="#1a1a2e", labelcolor="#ccc")
    for bar, val in zip(bars, probs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.3f}",
            ha="center",
            color="white",
            fontsize=9,
            fontweight="bold",
        )
    fig.tight_layout()
    return fig


def rotate_volume_and_cam(
    vol: np.ndarray,
    cam: Optional[np.ndarray],
    rot_x: float,
    rot_y: float,
    rot_z: float,
):
    """Rotate cả vol + cam, trả về bản mới (không sửa in-place)."""
    vol_out = vol
    cam_out = cam

    if rot_x != 0:
        vol_out = scipy_rotate(vol_out, rot_x, axes=(1, 2), reshape=False, mode="nearest")
        if cam_out is not None:
            cam_out = scipy_rotate(cam_out, rot_x, axes=(1, 2), reshape=False, mode="nearest")
    if rot_y != 0:
        vol_out = scipy_rotate(vol_out, rot_y, axes=(0, 2), reshape=False, mode="nearest")
        if cam_out is not None:
            cam_out = scipy_rotate(cam_out, rot_y, axes=(0, 2), reshape=False, mode="nearest")
    if rot_z != 0:
        vol_out = scipy_rotate(vol_out, rot_z, axes=(0, 1), reshape=False, mode="nearest")
        if cam_out is not None:
            cam_out = scipy_rotate(cam_out, rot_z, axes=(0, 1), reshape=False, mode="nearest")

    if cam_out is not None:
        cam_out = np.clip(cam_out, 0, 1)
    return vol_out, cam_out