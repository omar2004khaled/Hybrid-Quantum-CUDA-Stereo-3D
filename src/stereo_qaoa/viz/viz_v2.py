"""Publication-grade v2 visualizations:
  - 6-way Depth Comparison grids (GT, CPU, CUDA, Ideal QAOA, Noisy QAOA, Actual IBM QPU)
  - 6-way Disparity & Error grids
  - 4-angle 3D renders (Front, Side, Elevated, Oblique) + separate side-by-side 3D comparison sheet
  - 3D geometric Chamfer/accuracy audit against GT 3D point cloud
  - Presentation charts (v1 vs v2 accuracy jump, multi-scene accuracy, runtime breakdown, RU budget)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

from stereo_qaoa.datasets.pfm import StereoCalibration
from stereo_qaoa.viz.recon_3d import _render_zbuffered_view, build_3d_reconstruction


def render_4_angle_3d_views(pts: np.ndarray, cols: np.ndarray, title: str, out_path: Path) -> None:
    """Render Front, Side, Elevated, and Oblique 3D views (Section 8 requirement)."""
    views = [
        ("Front View (yaw=0°, pitch=4°)", 0.0, 4.0),
        ("Side Depth View (yaw=-48°, pitch=6°)", -48.0, 6.0),
        ("Elevated View (yaw=-18°, pitch=30°)", -18.0, 30.0),
        ("Oblique 3/4 View (yaw=+28°, pitch=14°)", 28.0, 14.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=150)
    for ax, (vtitle, yaw, pitch) in zip(axes.ravel(), views):
        img = _render_zbuffered_view(pts, cols, yaw_deg=yaw, pitch_deg=pitch, img_w=760, img_h=540)
        ax.imshow(img)
        ax.set_title(vtitle, fontsize=10.5, fontweight="bold")
        ax.axis("off")
    plt.suptitle(title, fontsize=13, fontweight="bold", y=1.005)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_6way_depth_comparison(
    scene_id: str,
    left_bgr: np.ndarray,
    disp_gt: np.ndarray,
    method_disps: dict[str, np.ndarray],
    method_metrics: dict[str, dict],
    calib: StereoCalibration,
    out_path: Path,
) -> None:
    """Save dedicated 6-panel side-by-side Depth comparison (GT, CPU, CUDA, Ideal, Noisy, Real QPU)."""
    gt_depth = calib.disparity_to_depth(disp_gt)
    zlo, zhi = float(np.nanpercentile(gt_depth, 2)), float(np.nanpercentile(gt_depth, 98))

    panels = [("Ground Truth Depth", gt_depth, None)]
    for label, dmap in method_disps.items():
        panels.append((label, calib.disparity_to_depth(dmap), method_metrics.get(label, {})))

    ncols = 3
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 4.4 * nrows), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (title, zmap, met) in zip(axes_flat, panels):
        im = ax.imshow(zmap, cmap="viridis_r", vmin=zlo, vmax=zhi)
        if met:
            ax.set_title(
                f"{title}\nDepth MAE={met.get('depth_mae_m', float('nan')):.4f}m | "
                f"RMSE={met.get('depth_rmse_m', float('nan')):.4f}m",
                fontsize=9.5, fontweight="bold",
            )
        else:
            ax.set_title(f"{title} ({zlo:.2f}–{zhi:.2f} m)", fontsize=10, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="Z (m)")
        ax.axis("off")

    for ax in axes_flat[len(panels):]:
        ax.axis("off")

    plt.suptitle(f"{scene_id} — Side-by-Side Metric Depth Comparison (Ground Truth vs. All Methods)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_6way_disparity_and_error_comparison(
    scene_id: str,
    left_bgr: np.ndarray,
    disp_gt: np.ndarray,
    method_disps: dict[str, np.ndarray],
    method_metrics: dict[str, dict],
    out_path: Path,
) -> None:
    """Save complete 2-row comparison: Row 1 Disparity maps, Row 2 Error maps (0..5 px)."""
    vmin, vmax = float(np.nanpercentile(disp_gt, 2)), float(np.nanpercentile(disp_gt, 98))
    items = list(method_disps.items())
    ncols = len(items) + 1  # +1 for Left / GT column

    fig, axes = plt.subplots(2, ncols, figsize=(3.9 * ncols, 7.2), dpi=150)
    axes[0, 0].imshow(cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title(f"{scene_id} — Left Rectified", fontsize=9.5, fontweight="bold")
    im_gt = axes[1, 0].imshow(disp_gt, cmap="turbo", vmin=vmin, vmax=vmax)
    axes[1, 0].set_title("Ground Truth Disparity", fontsize=9.5, fontweight="bold")
    plt.colorbar(im_gt, ax=axes[1, 0], fraction=0.046, pad=0.02)

    for j, (label, dmap) in enumerate(items, start=1):
        met = method_metrics.get(label, {})
        im_d = axes[0, j].imshow(dmap, cmap="turbo", vmin=vmin, vmax=vmax)
        axes[0, j].set_title(
            f"{label}\nMAE={met.get('disp_mae_px', 0):.2f}px | Bad2={met.get('bad_2px_pct', 0):.1f}%",
            fontsize=8.8, fontweight="bold",
        )
        plt.colorbar(im_d, ax=axes[0, j], fraction=0.046, pad=0.02)

        err = np.where(np.isfinite(disp_gt), np.abs(dmap - disp_gt), np.nan)
        im_e = axes[1, j].imshow(err, cmap="inferno", vmin=0.0, vmax=5.0)
        axes[1, j].set_title(
            f"Abs Error | Bnd={met.get('boundary_mae_px', 0):.2f}px",
            fontsize=8.8,
        )
        plt.colorbar(im_e, ax=axes[1, j], fraction=0.046, pad=0.02)

    for ax in axes.ravel():
        ax.axis("off")

    plt.suptitle(f"{scene_id} — Complete Disparity & Error Comparison", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_side_by_side_3d_comparison(
    scene_id: str,
    ply_paths: dict[str, Path],
    chamfer_stats: dict[str, dict],
    out_path: Path,
) -> None:
    """Render side-by-side 3D comparison across GT, CPU, CUDA, Ideal QAOA, and Real IBM QPU."""
    items = list(ply_paths.items())
    ncols = len(items)
    fig, axes = plt.subplots(2, ncols, figsize=(4.5 * ncols, 6.8), dpi=150)
    if ncols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for j, (label, ppath) in enumerate(items):
        pcd = o3d.io.read_point_cloud(str(ppath))
        pts = np.asarray(pcd.points)
        cols = np.asarray(pcd.colors)
        img1 = _render_zbuffered_view(pts, cols, yaw_deg=-26.0, pitch_deg=10.0, img_w=620, img_h=440)
        img2 = _render_zbuffered_view(pts, cols, yaw_deg=26.0, pitch_deg=22.0, img_w=620, img_h=440)
        st = chamfer_stats.get(label, {})
        sub_txt = (
            f"Chamfer={st['chamfer_l1_mm']:.1f}mm | <5cm={st['pct_within_50mm']:.1f}%"
            if "chamfer_l1_mm" in st
            else f"Reference ({len(pts):,} pts)"
        )
        axes[0, j].imshow(img1)
        axes[0, j].set_title(f"{label}\n{sub_txt}", fontsize=9.2, fontweight="bold")
        axes[1, j].imshow(img2)
        axes[1, j].set_title(f"Elevated Oblique ({len(pts):,} pts)", fontsize=8.8)
        axes[0, j].axis("off")
        axes[1, j].axis("off")

    plt.suptitle(f"{scene_id} — Side-by-Side 3D Point Cloud Comparison", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout(h_pad=1.6, w_pad=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def compute_3d_chamfer_vs_gt(pred_ply: Path, gt_ply: Path) -> dict:
    """Compute exact 3D Euclidean accuracy, completeness, and Chamfer L1 distance (mm) vs GT cloud."""
    pred = o3d.io.read_point_cloud(str(pred_ply))
    gt = o3d.io.read_point_cloud(str(gt_ply))
    d_p2g = np.asarray(pred.compute_point_cloud_distance(gt))
    d_g2p = np.asarray(gt.compute_point_cloud_distance(pred))
    return {
        "clean_points": int(len(pred.points)),
        "median_3d_err_mm": round(float(np.median(d_p2g) * 1000.0), 2),
        "mean_3d_err_mm": round(float(np.mean(d_p2g) * 1000.0), 2),
        "chamfer_l1_mm": round(float((np.mean(d_p2g) + np.mean(d_g2p)) * 500.0), 2),
        "pct_within_20mm": round(float((d_p2g < 0.020).mean() * 100.0), 2),
        "pct_within_50mm": round(float((d_p2g < 0.050).mean() * 100.0), 2),
    }
