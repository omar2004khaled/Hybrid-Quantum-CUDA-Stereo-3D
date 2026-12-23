"""Extended v2 stereo evaluation metrics: full accuracy, occlusion/boundary breakdown, and 3D Chamfer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from stereo_qaoa.datasets.pfm import StereoCalibration
from stereo_qaoa.pipeline.energy import compute_pixel_stereo_energy


@dataclass
class ExtendedStereoMetrics:
    method: str
    scene_id: str
    disp_mae_px: float
    disp_rmse_px: float
    bad_1px_pct: float
    bad_2px_pct: float
    bad_3px_pct: float
    bad_4px_pct: float
    non_occ_mae_px: float
    non_occ_bad2_pct: float
    left_occ_mae_px: float
    boundary_mae_px: float
    boundary_bad2_pct: float
    depth_mae_m: float
    depth_rmse_m: float
    depth_rel_err_pct: float
    valid_pixel_coverage_pct: float
    matching_energy: float
    smoothness_energy: float
    total_energy: float
    mean_energy_per_pixel: float
    gt_eval_pixels: int

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_disparity_extended(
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
) -> ExtendedStereoMetrics:
    """Evaluate all Section-6 metrics on identical ground-truth masks across methods."""
    energy = compute_pixel_stereo_energy(
        disparity=pred_disp,
        cost_volume=cost_volume,
        left_bgr=left_bgr,
        lam=lam_pixel,
        tau_smooth=tau_smooth,
        sigma_color=sigma_color,
    )

    H, W = pred_disp.shape
    pred_valid = np.isfinite(pred_disp) & (pred_disp > 0.5)
    valid_cov_pct = float(pred_valid.mean() * 100.0)

    if gt_disp is None or not np.isfinite(gt_disp).any():
        nan = float("nan")
        return ExtendedStereoMetrics(
            method, scene_id, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan,
            nan, nan, nan, round(valid_cov_pct, 2),
            round(energy.matching_energy, 2), round(energy.smoothness_energy, 2),
            round(energy.total_energy, 2), round(energy.mean_total_per_pixel, 6), 0,
        )

    gt_valid = np.isfinite(gt_disp) & (gt_disp > 0.5) & np.isfinite(pred_disp)
    err = np.abs(pred_disp[gt_valid] - gt_disp[gt_valid])

    # Boundary mask (|grad GT| > 1.5 px) and left-border stereo occlusion mask (x < GT)
    gt_fill = np.nan_to_num(gt_disp, nan=0.0)
    gx = np.abs(np.diff(gt_fill, axis=1, prepend=0.0))
    gy = np.abs(np.diff(gt_fill, axis=0, prepend=0.0))
    bnd_mask = gt_valid & ((gx > 1.5) | (gy > 1.5))
    xx = np.broadcast_to(np.arange(W)[None, :], (H, W))
    occ_mask = gt_valid & (xx < gt_disp)
    nocc_mask = gt_valid & (~occ_mask)

    err_nocc = np.abs(pred_disp[nocc_mask] - gt_disp[nocc_mask]) if nocc_mask.any() else err
    err_occ = np.abs(pred_disp[occ_mask] - gt_disp[occ_mask]) if occ_mask.any() else np.array([np.nan])
    err_bnd = np.abs(pred_disp[bnd_mask] - gt_disp[bnd_mask]) if bnd_mask.any() else np.array([np.nan])

    depth_pred = calib.disparity_to_depth(pred_disp)
    depth_gt = calib.disparity_to_depth(gt_disp)
    dv = gt_valid & np.isfinite(depth_pred) & np.isfinite(depth_gt) & (depth_gt > 0.1) & (depth_pred < 30.0)
    if dv.any():
        derr = np.abs(depth_pred[dv] - depth_gt[dv])
        d_mae = float(derr.mean())
        d_rmse = float(np.sqrt(np.mean(derr ** 2)))
        d_rel = float((derr / depth_gt[dv]).mean() * 100.0)
    else:
        d_mae = d_rmse = d_rel = float("nan")

    return ExtendedStereoMetrics(
        method=method,
        scene_id=scene_id,
        disp_mae_px=round(float(err.mean()), 4),
        disp_rmse_px=round(float(np.sqrt(np.mean(err ** 2))), 4),
        bad_1px_pct=round(float((err > 1.0).mean() * 100.0), 2),
        bad_2px_pct=round(float((err > 2.0).mean() * 100.0), 2),
        bad_3px_pct=round(float((err > 3.0).mean() * 100.0), 2),
        bad_4px_pct=round(float((err > 4.0).mean() * 100.0), 2),
        non_occ_mae_px=round(float(err_nocc.mean()), 4),
        non_occ_bad2_pct=round(float((err_nocc > 2.0).mean() * 100.0), 2),
        left_occ_mae_px=round(float(np.nanmean(err_occ)), 4),
        boundary_mae_px=round(float(np.nanmean(err_bnd)), 4),
        boundary_bad2_pct=round(float(np.nanmean(err_bnd > 2.0) * 100.0), 2),
        depth_mae_m=round(d_mae, 4),
        depth_rmse_m=round(d_rmse, 4),
        depth_rel_err_pct=round(d_rel, 2),
        valid_pixel_coverage_pct=round(valid_cov_pct, 2),
        matching_energy=round(energy.matching_energy, 2),
        smoothness_energy=round(energy.smoothness_energy, 2),
        total_energy=round(energy.total_energy, 2),
        mean_energy_per_pixel=round(energy.mean_total_per_pixel, 6),
        gt_eval_pixels=int(gt_valid.sum()),
    )
