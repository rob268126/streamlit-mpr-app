from typing import List, Optional, Tuple

import numpy as np
import torch
from scipy.ndimage import rotate as scipy_rotate


def advanced_mpr_tta(
    model: torch.nn.Module,
    vol_tensor: torch.Tensor,
    angles_deg: Optional[List[Tuple[float, float, float]]] = None,
    device: str = "cpu",
) -> Tuple[float, np.ndarray, List[Tuple[float, float, float]]]:
    if angles_deg is None:
        angles_deg = [
            (0, 0, 0),
            (90, 0, 0),
            (0, 90, 0),
            (45, 0, 0),
            (0, 45, 0),
            (30, 30, 0),
            (-30, 30, 0),
            (15, -15, 45),
        ]

    model.eval()
    probs_all = []
    vol_np = vol_tensor[0, 0].cpu().numpy()  # (D, H, W)

    with torch.no_grad():
        for ax, ay, az in angles_deg:
            if ax == 0 and ay == 0 and az == 0:
                rotated = vol_np
            else:
                rotated = vol_np
                if ax != 0:
                    rotated = scipy_rotate(rotated, ax, axes=(1, 2), reshape=False, mode="nearest")
                if ay != 0:
                    rotated = scipy_rotate(rotated, ay, axes=(0, 2), reshape=False, mode="nearest")
                if az != 0:
                    rotated = scipy_rotate(rotated, az, axes=(0, 1), reshape=False, mode="nearest")

            t = torch.from_numpy(rotated).float().unsqueeze(0).unsqueeze(0).to(device)
            prob = torch.sigmoid(model(t)).item()
            probs_all.append(prob)
            del t  # giải phóng ngay

    return float(np.mean(probs_all)), np.array(probs_all, dtype=np.float32), angles_deg