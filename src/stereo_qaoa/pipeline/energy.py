"""Unified stereo MRF energy objective E(D) = sum C(p, Dp) + lambda * sum w_pq V(Dp, Dq).

Used identically to evaluate Classical CPU, CUDA, Classical QUBO, Simulated QAOA,
and Real IBM QPU QAOA solutions on the exact same mathematical energy functional.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StereoEnergyBreakdown:
    matching_energy: float
    smoothness_energy: float
    total_energy: float
    mean_matching_per_pixel: float
    mean_smoothness_per_pixel: float
    mean_total_per_pixel: float


def compute_pixel_stereo_energy(
    disparity: np.ndarray,
    cost_volume: np.ndarray,
    left_bgr: np.ndarray,
    lam: float = 0.15,
    tau_smooth: float = 6.0,
    sigma_color: float = 20.0,
) -> StereoEnergyBreakdown:
    """Evaluate exact pixel-level stereo MRF energy E(D) on a common cost volume.

    E(D) = sum_p C(p, clamp(round(D_p))) + lam * sum_{(p,q) in N4} w_pq * min(|D_p - D_q|, tau_smooth)
    where w_pq = exp(-||I(p) - I(q)||_2 / sigma_color).
    """
    H, W, D = cost_volume.shape
    d_float = np.nan_to_num(disparity.astype(np.float64), nan=0.0)
    d_idx = np.clip(np.rint(d_float).astype(np.int64), 0, D - 1)

    yy, xx = np.indices((H, W))
    c_vals = cost_volume[yy, xx, d_idx].astype(np.float64)
    matching = float(c_vals.sum())

    img = left_bgr.astype(np.float64)
    # Horizontal neighbors (p=(y,x), q=(y,x+1))
    diff_c_h = np.linalg.norm(img[:, :-1, :] - img[:, 1:, :], axis=2)
    w_h = np.exp(-diff_c_h / sigma_color)
    v_h = np.minimum(np.abs(d_float[:, :-1] - d_float[:, 1:]), tau_smooth)

    # Vertical neighbors (p=(y,x), q=(y+1,x))
    diff_c_v = np.linalg.norm(img[:-1, :, :] - img[1:, :, :], axis=2)
    w_v = np.exp(-diff_c_v / sigma_color)
    v_v = np.minimum(np.abs(d_float[:-1, :] - d_float[1:, :]), tau_smooth)

    smoothness = float(lam * (np.sum(w_h * v_h) + np.sum(w_v * v_v)))
    total = matching + smoothness
    n_pix = float(H * W)

    return StereoEnergyBreakdown(
        matching_energy=matching,
        smoothness_energy=smoothness,
        total_energy=total,
        mean_matching_per_pixel=matching / n_pix,
        mean_smoothness_per_pixel=smoothness / n_pix,
        mean_total_per_pixel=total / n_pix,
    )


def compute_region_mrf_energy(
    region_disparities: np.ndarray,
    region_costs: np.ndarray,
    edges: np.ndarray,
    edge_weights: np.ndarray,
    lam_reg: float = 0.12,
    tau_smooth: float = 8.0,
) -> tuple[float, float, float]:
    """Evaluate exact region-level stereo MRF energy on the Region Adjacency Graph.

    Returns (total_energy, matching_energy, smoothness_energy).
    """
    N, D = region_costs.shape
    d_idx = np.clip(np.rint(region_disparities).astype(np.int64), 0, D - 1)
    matching = float(np.sum(region_costs[np.arange(N), d_idx]))

    if len(edges) == 0:
        return matching, matching, 0.0

    u = edges[:, 0]
    v = edges[:, 1]
    diff = np.minimum(np.abs(region_disparities[u] - region_disparities[v]), tau_smooth)
    smoothness = float(lam_reg * np.sum(edge_weights * diff))
    return matching + smoothness, matching, smoothness
