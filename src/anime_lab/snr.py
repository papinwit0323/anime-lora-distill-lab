"""Min-SNR-gamma loss weighting (Hang et al., ICCV 2023) — pure NumPy + lazy PyTorch."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_snr_np(alphas_cumprod: np.ndarray, timesteps: np.ndarray) -> np.ndarray:
    """Compute exact diffusion SNR(t) = alpha_bar_t / (1 - alpha_bar_t)."""
    ac = np.asarray(alphas_cumprod, dtype=np.float64)
    ts = np.asarray(timesteps, dtype=np.int64)
    alpha_t = np.clip(ac[ts], 1e-12, 1.0 - 1e-12)
    return alpha_t / (1.0 - alpha_t)


def min_snr_weights_np(
    alphas_cumprod: np.ndarray,
    timesteps: np.ndarray,
    gamma: float = 5.0,
    prediction_type: str = "epsilon",
) -> np.ndarray:
    """Compute Min-SNR-gamma weights:

    - ``epsilon``: ``min(SNR, gamma) / SNR``
    - ``v_prediction``: ``min(SNR, gamma) / (SNR + 1)``
    """
    if gamma <= 0.0:
        return np.ones(len(timesteps), dtype=np.float32)
    snr = compute_snr_np(alphas_cumprod, timesteps)
    clipped = np.minimum(snr, float(gamma))
    if prediction_type == "epsilon":
        w = clipped / np.maximum(snr, 1e-12)
    elif prediction_type == "v_prediction":
        w = clipped / (snr + 1.0)
    else:
        raise ValueError(f"Unsupported prediction_type: {prediction_type!r}")
    return w.astype(np.float32)


def min_snr_weights_torch(
    alphas_cumprod: Any,
    timesteps: Any,
    gamma: float = 5.0,
    prediction_type: str = "epsilon",
) -> Any:
    import torch

    if gamma <= 0.0:
        return torch.ones_like(timesteps, dtype=torch.float32)
    alpha_t = alphas_cumprod.to(device=timesteps.device, dtype=torch.float32)[timesteps].clamp(1e-7, 1.0 - 1e-7)
    snr = alpha_t / (1.0 - alpha_t)
    clipped = torch.clamp(snr, max=float(gamma))
    if prediction_type == "epsilon":
        return clipped / snr.clamp(min=1e-7)
    if prediction_type == "v_prediction":
        return clipped / (snr + 1.0)
    raise ValueError(f"Unsupported prediction_type: {prediction_type!r}")
