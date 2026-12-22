"""Quantitative stereo disparity, depth, and MRF energy evaluation metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from stereo_qaoa.datasets.pfm import StereoCalibration
from stereo_qaoa.pipeline.energy import compute_pixel_stereo_energy


@dataclass
class StereoQualityMetrics:
    method: str
    scene_id: str
    disp_mae_px: float
    disp_rmse_px: float
    bad_1px_pct: float
    bad_2px_pct: float
    bad_4px_pct: float
    depth_mae_m: float
    depth_rmse_m: float
    depth_rel_err_pct: float
    matching_energy: float
    smoothness_energy: float
    total_energy: float
    mean_energy_per_pixel: float
    valid_gt_pixels: int

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_disparity_map(
    method: str,
    scene_id: str,
    pred_disp: np.ndarray,
    gt_disp: Optional[np.ndarray],
    cost_volume: np.ndarray,
    left_bgr: np.ndarray,
    calib: StereoCalibration,
    lam_pixel: float = 0.12,
    tau_smooth: float = 6.0,
    sigma_color: float = 20.0,
) -> StereoQualityMetrics:
    """Compute standardized accuracy, depth, and unified MRF energy metrics."""
    energy = compute_pixel_stereo_energy(
        disparity=pred_disp,
        cost_volume=cost_volume,
        left_bgr=left_bgr,
        lam=lam_pixel,
        tau_smooth=tau_smooth,
        sigma_color=sigma_color,
    )

    if gt_disp is not None and np.isfinite(gt_disp).any():
        valid = np.isfinite(gt_disp) & (gt_disp > 0.5) & np.isfinite(pred_disp)
        err = np.abs(pred_disp[valid] - gt_disp[valid])
        mae = float(err.mean())
        rmse = float(np.sqrt(np.mean(err * err)))
        bad1 = float((err > 1.0).mean() * 100.0)
        bad2 = float((err > 2.0).mean() * 100.0)
        bad4 = float((err > 4.0).mean() * 100.0)

        depth_pred = calib.disparity_to_depth(pred_disp)
        depth_gt = calib.disparity_to_depth(gt_disp)
        dvalid = valid & np.isfinite(depth_pred) & np.isfinite(depth_gt) & (depth_gt > 0.1) & (depth_pred < 30.0)
        if dvalid.any():
            derr = np.abs(depth_pred[dvalid] - depth_gt[dvalid])
            depth_mae = float(derr.mean())
            depth_rmse = float(np.sqrt(np.mean(derr * derr)))
            depth_rel = float((derr / depth_gt[dvalid]).mean() * 100.0)
        else:
            depth_mae = depth_rmse = depth_rel = float("nan")
        n_valid = int(valid.sum())
    else:
        mae = rmse = bad1 = bad2 = bad4 = depth_mae = depth_rmse = depth_rel = float("nan")
        n_valid = 0

    return StereoQualityMetrics(
        method=method,
        scene_id=scene_id,
        disp_mae_px=round(mae, 4),
        disp_rmse_px=round(rmse, 4),
        bad_1px_pct=round(bad1, 2),
        bad_2px_pct=round(bad2, 2),
        bad_4px_pct=round(bad4, 2),
        depth_mae_m=round(depth_mae, 4),
        depth_rmse_m=round(depth_rmse, 4),
        depth_rel_err_pct=round(depth_rel, 2),
        matching_energy=round(energy.matching_energy, 2),
        smoothness_energy=round(energy.smoothness_energy, 2),
        total_energy=round(energy.total_energy, 2),
        mean_energy_per_pixel=round(energy.mean_total_per_pixel, 6),
        valid_gt_pixels=n_valid,
    )
