import os
import tempfile
from typing import Optional, Tuple

import streamlit as st
import torch

from models import MPR_ResNet18_3D

DEFAULT_WEIGHT_PATH = "weights/23-06-best_mpr_resnet18_3d.pth"


def load_model_from_path(path: str, device: torch.device) -> torch.nn.Module:
    """Load model từ đường dẫn local."""
    model = MPR_ResNet18_3D().to(device)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def load_model(
    uploaded_weights,
    device: torch.device,
    default_path: str = DEFAULT_WEIGHT_PATH,
) -> Tuple[Optional[torch.nn.Module], str, bool]:
    """
    Cases:
    1. File upload từ sidebar
    2. File mặc định (default_path)
    3. None

    Returns:
        model, source ("upload" | "default" | "none"), success (bool)
    """
    # Upload
    if uploaded_weights is not None:
        try:
            with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
                f.write(uploaded_weights.read())
                tmp_path = f.name

            model = load_model_from_path(tmp_path, device)
            os.unlink(tmp_path)
            return model, "upload", True
        except Exception as e:
            st.error(f"Lỗi load model từ file upload: {e}")
            return None, "none", False

    # Default
    if os.path.exists(default_path):
        try:
            model = load_model_from_path(default_path, device)
            return model, "default", True
        except Exception as e:
            st.error(f"Lỗi load model mặc định (`{default_path}`): {e}")
            return None, "none", False

    # 3. None
    return None, "none", False