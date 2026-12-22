"""Quantitative and visual evaluation of stereo dataset candidates."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stereo_qaoa.datasets.pfm import StereoCalibration, parse_calib_txt, read_pfm


@dataclass
class SceneCandidateMetrics:
    scene_id: str
    dataset: str
    scene_dir: str
    width: int
    height: int
    ndisp: int
    baseline: float
    baseline_unit: str
    fx: float
    laplacian_var: float
    mean_grad_mag: float
    low_texture_pct: float
    gt_valid_pct: float
    disp_p05: float
    disp_p50: float
    disp_p95: float
    disp_dynamic_range: float
    depth_min_m: float
    depth_max_m: float
    depth_ratio_95_05: float
    epipolar_dy_median_px: float
    epipolar_dy_p90_px: float
    epipolar_matches: int
    suitability_score: float


def measure_epipolar_alignment(
    left_bgr: np.ndarray, right_bgr: np.ndarray, max_dim: int = 1000
) -> tuple[float, float, int]:
    """Measure vertical epipolar residual |y_L - y_R| using SIFT/ORB + Lowe ratio test."""
    h, w = left_bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        lg = cv2.cvtColor(
            cv2.resize(left_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        rg = cv2.cvtColor(
            cv2.resize(right_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
    else:
        lg = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
        rg = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

    try:
        det = cv2.SIFT_create(nfeatures=2500)
        norm = cv2.NORM_L2
    except Exception:
        det = cv2.ORB_create(nfeatures=2500)
        norm = cv2.NORM_HAMMING

    kp1, des1 = det.detectAndCompute(lg, None)
    kp2, des2 = det.detectAndCompute(rg, None)
    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return float("nan"), float("nan"), 0

    bf = cv2.BFMatcher(norm)
    matches = bf.knnMatch(des1, des2, k=2)
    dys = []
    for pair in matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.72 * n.distance:
            x1, y1 = kp1[m.queryIdx].pt
            x2, y2 = kp2[m.trainIdx].pt
            dx = (x1 - x2) / scale
            dy = abs(y1 - y2) / scale
            # Keep physically plausible horizontal stereo correspondences
            if dx > 0 and dx < w * 0.4 and dy < h * 0.05:
                dys.append(dy)

    if not dys:
        return float("nan"), float("nan"), 0
    arr = np.array(dys, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 90)), int(arr.size)


def evaluate_candidate(
    scene_id: str,
    dataset: str,
    scene_dir: Path,
    left_name: str = "im0.png",
    right_name: str = "im1.png",
    disp_name: str = "disp0.pfm",
    calib_name: str = "calib.txt",
    baseline_unit: str = "mm",
) -> tuple[SceneCandidateMetrics, np.ndarray, np.ndarray, Optional[np.ndarray], StereoCalibration]:
    """Evaluate a single stereo scene candidate."""
    left_bgr = cv2.imread(str(scene_dir / left_name), cv2.IMREAD_COLOR)
    right_bgr = cv2.imread(str(scene_dir / right_name), cv2.IMREAD_COLOR)
    if left_bgr is None or right_bgr is None:
        raise FileNotFoundError(f"Could not read stereo pair in {scene_dir}")

    calib = parse_calib_txt(scene_dir / calib_name, baseline_unit=baseline_unit)
    disp_path = scene_dir / disp_name
    disp_gt: Optional[np.ndarray] = None
    if disp_path.exists():
        disp_gt, _ = read_pfm(disp_path)
        disp_gt = np.where(np.isfinite(disp_gt) & (disp_gt > 0), disp_gt, np.nan)

    # Evaluate texture and sharpness on normalized ~960px width so cross-dataset comparison is fair
    h, w = left_bgr.shape[:2]
    eval_scale = min(1.0, 960.0 / w)
    lg = cv2.cvtColor(
        cv2.resize(left_bgr, (int(round(w * eval_scale)), int(round(h * eval_scale))), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2GRAY,
    )
    lap_var = float(cv2.Laplacian(lg, cv2.CV_64F).var())
    gx = cv2.Sobel(lg, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(lg, cv2.CV_64F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    mean_grad = float(gmag.mean())
    low_tex_pct = float((gmag < 12.0).mean() * 100.0)

    dy_med, dy_p90, n_matches = measure_epipolar_alignment(left_bgr, right_bgr)

    if disp_gt is not None and np.isfinite(disp_gt).any():
        valid = np.isfinite(disp_gt) & (disp_gt > 0)
        gt_valid_pct = float(valid.mean() * 100.0)
        vals = disp_gt[valid]
        p05, p50, p95 = [float(np.percentile(vals, q)) for q in (5, 50, 95)]
        dyn_range = p95 - p05
        depth = calib.disparity_to_depth(disp_gt)
        dvalid = depth[np.isfinite(depth) & (depth > 0)]
        d05 = float(np.percentile(dvalid, 5))
        d95 = float(np.percentile(dvalid, 95))
        depth_ratio = d95 / max(d05, 1e-6)
    else:
        gt_valid_pct = 0.0
        p05 = p50 = p95 = dyn_range = 0.0
        d05 = d95 = depth_ratio = 0.0

    # Composite suitability score (0-100): sharpness, texture, GT coverage, depth variation, epipolar quality
    score_sharp = min(1.0, lap_var / 600.0) * 18.0
    score_tex = min(1.0, mean_grad / 45.0) * 18.0 + max(0.0, (1.0 - low_tex_pct / 75.0)) * 10.0
    score_gt = min(1.0, gt_valid_pct / 85.0) * 20.0
    score_depth = min(1.0, (dyn_range / max(calib.ndisp, 1)) / 0.55) * 12.0 + min(1.0, (depth_ratio - 1.0) / 1.8) * 12.0
    score_epi = (max(0.0, 1.0 - (dy_med if np.isfinite(dy_med) else 5.0) / 2.0)) * 10.0
    suitability = round(score_sharp + score_tex + score_gt + score_depth + score_epi, 2)

    metrics = SceneCandidateMetrics(
        scene_id=scene_id,
        dataset=dataset,
        scene_dir=str(scene_dir),
        width=w,
        height=h,
        ndisp=calib.ndisp,
        baseline=calib.baseline,
        baseline_unit=baseline_unit,
        fx=round(calib.fx, 2),
        laplacian_var=round(lap_var, 1),
        mean_grad_mag=round(mean_grad, 2),
        low_texture_pct=round(low_tex_pct, 1),
        gt_valid_pct=round(gt_valid_pct, 1),
        disp_p05=round(p05, 2),
        disp_p50=round(p50, 2),
        disp_p95=round(p95, 2),
        disp_dynamic_range=round(dyn_range, 2),
        depth_min_m=round(d05, 3),
        depth_max_m=round(d95, 3),
        depth_ratio_95_05=round(depth_ratio, 2),
        epipolar_dy_median_px=round(dy_med, 3) if np.isfinite(dy_med) else -1.0,
        epipolar_dy_p90_px=round(dy_p90, 3) if np.isfinite(dy_p90) else -1.0,
        epipolar_matches=n_matches,
        suitability_score=suitability,
    )
    return metrics, left_bgr, right_bgr, disp_gt, calib


def save_candidate_contact_sheet(
    items: list[tuple[SceneCandidateMetrics, np.ndarray, np.ndarray, Optional[np.ndarray]]],
    out_path: Path,
) -> None:
    """Create a high-resolution visual contact sheet of candidate stereo pairs & GT disparities."""
    n = len(items)
    fig, axes = plt.subplots(n, 3, figsize=(15, 3.3 * n), dpi=140)
    if n == 1:
        axes = np.array([axes])

    for i, (m, left_bgr, right_bgr, disp_gt) in enumerate(items):
        l_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
        r_rgb = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB)
        axes[i, 0].imshow(l_rgb)
        axes[i, 0].set_title(
            f"{m.scene_id} ({m.dataset}) — Left ({m.width}x{m.height})", fontsize=9, fontweight="bold"
        )
        axes[i, 0].axis("off")

        axes[i, 1].imshow(r_rgb)
        axes[i, 1].set_title(
            f"Right | epi |dy|={m.epipolar_dy_median_px:.2f}px | grad={m.mean_grad_mag:.1f}",
            fontsize=9,
        )
        axes[i, 1].axis("off")

        if disp_gt is not None and np.isfinite(disp_gt).any():
            vmin, vmax = np.nanpercentile(disp_gt, [2, 98])
            im = axes[i, 2].imshow(disp_gt, cmap="turbo", vmin=vmin, vmax=vmax)
            axes[i, 2].set_title(
                f"GT Disparity (valid={m.gt_valid_pct:.1f}%, Δd={m.disp_dynamic_range:.1f}, score={m.suitability_score:.1f})",
                fontsize=9,
            )
            plt.colorbar(im, ax=axes[i, 2], fraction=0.046, pad=0.02)
        else:
            axes[i, 2].text(0.5, 0.5, "No GT", ha="center", va="center")
        axes[i, 2].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_metrics_json(metrics: list[SceneCandidateMetrics], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps([asdict(m) for m in metrics], indent=2), encoding="utf-8")
