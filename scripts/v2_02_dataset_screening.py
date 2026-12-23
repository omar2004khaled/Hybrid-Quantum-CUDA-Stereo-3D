"""Phase 2: Expanded Stereo Dataset Screening (10 Middlebury 2014 + 4 ETH3D scenes).
Downloads additional Middlebury 2014 scenes, runs initial CPU & CUDA stereo reconstructions
and 3D preview renders on every RGB candidate, and produces visual screening contact sheets
so the final 3-5 scene suite is chosen based on real quantitative & visual 3D evidence.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stereo_qaoa.datasets.download import download_middlebury_scenes
from stereo_qaoa.datasets.selection import evaluate_candidate
from stereo_qaoa.evaluation.metrics import evaluate_disparity_map
from stereo_qaoa.pipeline.classical_cpu import run_cpu_sgbm
from stereo_qaoa.pipeline.classical_cuda import run_cuda_sgm
from stereo_qaoa.pipeline.cuda_backend import compute_cost_volume_cuda
from stereo_qaoa.pipeline.preprocess import load_and_preprocess_scene
from stereo_qaoa.viz.recon_3d import _render_zbuffered_view
from stereo_qaoa.pipeline.cuda_backend import backproject_3d_cuda


def _quick_3d_preview(left_bgr: np.ndarray, disp: np.ndarray, calib) -> np.ndarray:
    """Fast 3/4 oblique 3D render for visual screening of candidate scenes."""
    xyz, _ = backproject_3d_cuda(disp, calib, min_disp=1.0)
    rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    d_f = np.nan_to_num(disp.astype(np.float32), nan=0.0)
    gx = np.abs(cv2.Sobel(d_f, cv2.CV_32F, 1, 0, ksize=3)) / 4.0
    gy = np.abs(cv2.Sobel(d_f, cv2.CV_32F, 0, 1, ksize=3)) / 4.0
    gmag = np.hypot(gx, gy)
    Z = xyz[:, :, 2]
    zv = Z[np.isfinite(Z) & (Z > 0.2) & (Z < 15.0)]
    if zv.size < 100:
        return np.zeros((360, 480, 3), dtype=np.uint8)
    zlo, zhi = float(np.percentile(zv, 0.5)), float(np.percentile(zv, 99.5))
    mask = np.isfinite(Z) & (Z >= zlo) & (Z <= zhi) & (gmag <= 2.6)
    mask[:3, :] = False; mask[-3:, :] = False; mask[:, :3] = False; mask[:, -3:] = False
    pts = xyz[mask].astype(np.float64)
    cols = rgb[mask]
    pts[:, 1] = -pts[:, 1]
    pts[:, 2] = -pts[:, 2]
    return _render_zbuffered_view(pts, cols, yaw_deg=-26.0, pitch_deg=12.0, img_w=540, img_h=380, splat_radius=1)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data/raw"
    out_dir = root / "outputs/v2_datasets"
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_cfg = yaml.safe_load((root / "configs/experiments.yaml").read_text(encoding="utf-8"))

    # Download 5 additional visually rich Middlebury 2014 scenes alongside our existing 5
    all_mb_scenes = [
        "Motorcycle", "Adirondack", "Vintage", "Piano", "Backpack",
        "Playroom", "Jadeplant", "Pipes", "Recycle", "Playtable",
    ]
    mb_paths = download_middlebury_scenes(all_mb_scenes, raw_dir, variant="perfect")

    records = []
    visual_rows = []

    cv_p = exp_cfg["cost_volume"]
    en_p = exp_cfg["energy"]
    cpu_p = exp_cfg["cpu_sgbm"]
    cuda_p = exp_cfg["cuda_sgm"]

    for idx, name in enumerate(all_mb_scenes):
        sdir = mb_paths[f"{name}-perfect"]
        print(f"\n[Screening {idx+1}/{len(all_mb_scenes)}] {name}-perfect ...")
        cand_m, _, _, _, _ = evaluate_candidate(
            f"{name}-perfect", "Middlebury2014", sdir, "im0.png", "im1.png", "disp0.pfm", "calib.txt", "mm"
        )
        scene = load_and_preprocess_scene(
            name, "Middlebury2014", sdir, target_width=720,
            left_name="im0.png", right_name="im1.png", disp_name="disp0.pfm", calib_name="calib.txt", baseline_unit="mm",
        )
        cost_vol, _, _, _ = compute_cost_volume_cuda(scene.left_rect, scene.right_rect, scene.num_disp, **cv_p)
        r_cpu = run_cpu_sgbm(scene.left_rect, scene.right_rect, scene.num_disp, **cpu_p)
        r_cuda = run_cuda_sgm(scene.left_rect, scene.right_rect, scene.num_disp, **cv_p, **cuda_p, warmup=(idx == 0))

        m_cpu = evaluate_disparity_map(
            "CPU", name, r_cpu.disparity, scene.disp_gt, cost_vol, scene.left_rect, scene.calib,
            en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"],
        )
        m_cuda = evaluate_disparity_map(
            "CUDA", name, r_cuda.disparity, scene.disp_gt, cost_vol, scene.left_rect, scene.calib,
            en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"],
        )
        # Boundary & occlusion density
        gt = scene.disp_gt
        gt_v = np.isfinite(gt) & (gt > 0.5)
        gx = np.abs(np.diff(np.nan_to_num(gt, nan=0.0), axis=1, prepend=0.0))
        gy = np.abs(np.diff(np.nan_to_num(gt, nan=0.0), axis=0, prepend=0.0))
        bnd_pct = float(((gx > 1.5) | (gy > 1.5) & gt_v).mean() * 100.0)

        preview_3d = _quick_3d_preview(scene.left_rect, r_cuda.disparity, scene.calib)
        visual_rows.append((name, scene.left_rect, scene.disp_gt, r_cuda.disparity, preview_3d, m_cpu, m_cuda, cand_m))

        rec = {
            **asdict(cand_m),
            "work_res": [int(scene.left_rect.shape[1]), int(scene.left_rect.shape[0])],
            "work_num_disp": int(scene.num_disp),
            "boundary_pixel_pct": round(bnd_pct, 2),
            "cpu_mae_px": m_cpu.disp_mae_px,
            "cpu_bad2_pct": m_cpu.bad_2px_pct,
            "cuda_mae_px": m_cuda.disp_mae_px,
            "cuda_bad2_pct": m_cuda.bad_2px_pct,
            "cuda_depth_mae_m": m_cuda.depth_mae_m,
            "cuda_wall_ms": r_cuda.timings_ms["total_ms"],
        }
        records.append(rec)
        print(
            f"  {name:12s} | res={rec['work_res'][0]}x{rec['work_res'][1]} D={scene.num_disp:3d} | "
            f"GT={cand_m.gt_valid_pct:5.1f}% | depth={cand_m.depth_min_m:.2f}-{cand_m.depth_max_m:.2f}m ({cand_m.depth_ratio_95_05:.2f}x) | "
            f"CPU MAE={m_cpu.disp_mae_px:.2f}px | CUDA MAE={m_cuda.disp_mae_px:.2f}px (Bad2={m_cuda.bad_2px_pct:.1f}%, Z={m_cuda.depth_mae_m:.3f}m)"
        )

    # Save master visual screening contact sheet (2 pages of 5 scenes each for high readability)
    for page in (0, 1):
        sub = visual_rows[page * 5 : (page + 1) * 5]
        if not sub:
            continue
        fig, axes = plt.subplots(len(sub), 4, figsize=(18, 3.3 * len(sub)), dpi=140)
        if len(sub) == 1:
            axes = np.array([axes])
        for i, (name, l_bgr, disp_gt, disp_cu, p3d, m_cpu, m_cu, cm) in enumerate(sub):
            vmin, vmax = float(np.nanpercentile(disp_gt, 2)), float(np.nanpercentile(disp_gt, 98))
            axes[i, 0].imshow(cv2.cvtColor(l_bgr, cv2.COLOR_BGR2RGB))
            axes[i, 0].set_title(f"{name} ({cm.width}x{cm.height}, GT={cm.gt_valid_pct:.1f}%)", fontsize=9.5, fontweight="bold")
            axes[i, 1].imshow(disp_gt, cmap="turbo", vmin=vmin, vmax=vmax)
            axes[i, 1].set_title(f"GT Disparity (depth {cm.depth_min_m:.1f}-{cm.depth_max_m:.1f}m)", fontsize=9)
            axes[i, 2].imshow(disp_cu, cmap="turbo", vmin=vmin, vmax=vmax)
            axes[i, 2].set_title(f"CUDA SGM | MAE={m_cu.disp_mae_px:.2f}px, Bad2={m_cu.bad_2px_pct:.1f}% (CPU={m_cpu.disp_mae_px:.2f})", fontsize=9)
            axes[i, 3].imshow(p3d)
            axes[i, 3].set_title(f"Initial CUDA 3D Preview (Z MAE={m_cu.depth_mae_m:.3f}m)", fontsize=9)
            for c in range(4):
                axes[i, c].axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / f"screening_page{page+1}.png", bbox_inches="tight")
        plt.close(fig)

    (out_dir / "expanded_candidates_screening.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"\nSaved expanded dataset screening results to {out_dir}")


if __name__ == "__main__":
    main()
