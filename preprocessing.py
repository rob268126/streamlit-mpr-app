import os
import tempfile
from typing import Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom


def normalize_ct(volume: np.ndarray, hu_min: float = -200, hu_max: float = 800) -> np.ndarray:
    volume = np.clip(volume, hu_min, hu_max)
    volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-8)
    return volume.astype(np.float32)


def resize_volume(vol: np.ndarray, target_size: Tuple[int, int, int] = (96, 96, 96)) -> np.ndarray:
    factors = [t / s for t, s in zip(target_size, vol.shape)]
    return zoom(vol, factors, order=1).astype(np.float32)


def load_nifti(uploaded_file) -> Tuple[np.ndarray, Tuple[float, ...]]:
    with tempfile.NamedTemporaryFile(suffix=".nii", delete=False) as f:
        f.write(uploaded_file.read())
        tmp_path = f.name
    try:
        img = nib.load(tmp_path)
        data = img.get_fdata().astype(np.float32)
        spacing = img.header.get_zooms()
    finally:
        os.unlink(tmp_path)
    return data, spacing