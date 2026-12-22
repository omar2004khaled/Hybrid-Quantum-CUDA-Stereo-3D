"""Phase 3: Validate stereo rectification, CPU StereoSGBM baseline, and Native CUDA SGM pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stereo_qaoa.evaluation.metrics import evaluate_disparity_map
from stereo_qaoa.pipeline.classical_cpu import compute_cost_volume_cpu_reference, run_cpu_sgbm
from stereo_qaoa.pipeline.classical_cuda import run_cuda_sgm
from stereo_qaoa.pipeline.cuda_backend import compute_cost_volume_cuda
from stereo_qaoa.pipeline.preprocess import load_and_preprocess_scene, rectify_uncalibrated_pair


def save_epipolar_overlay(left_bgr: np.ndarray, right_bgr: np.ndarray, title: str, out_path: Path) -> None:
    """Save side-by-side stereo pair with horizontal green epipolar guide lines."""
    combo = np.concatenate([left_bgr, right_bgr], axis=1)
    h, w = combo.shape[:2]
    for y in range(25, h, 35):
        cv2.line(combo, (0, y), (w - 1, y), (0, 230, 60), 1)
    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=140)
    ax.imshow(cv2.cvtColor(combo, cv2.COLOR_BGR2RGB))
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_cpu_cuda_comparison_plot(
    scene_id: str,
    left_bgr: np.ndarray,
    disp_gt: np.ndarray,
    disp_cpu: np.ndarray,
    disp_cuda: np.ndarray,
    m_cpu,
    m_cuda,
    out_path: Path,
) -> None:
    vmin = float(np.nanpercentile(disp_gt, 2))
    vmax = float(np.nanpercentile(disp_gt, 98))
    err_cpu = np.where(np.isfinite(disp_gt), np.abs(disp_cpu - disp_gt), np.nan)
    err_cuda = np.where(np.isfinite(disp_gt), np.abs(disp_cuda - disp_gt), np.nan)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), dpi=140)
    axes[0, 0].imshow(cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title(f"{scene_id} — Left Rectified", fontweight="bold")

    im0 = axes[0, 1].imshow(disp_gt, cmap="turbo", vmin=vmin, vmax=vmax)
    axes[0, 1].set_title("Ground Truth Disparity (px)")
    plt.colorbar(im0, ax=axes[0, 1], fraction=0.046, pad=0.02)

    im1 = axes[0, 2].imshow(disp_cpu, cmap="turbo", vmin=vmin, vmax=vmax)
    axes[0, 2].set_title(f"CPU StereoSGBM | MAE={m_cpu.disp_mae_px:.2f}px, Bad2={m_cpu.bad_2px_pct:.1f}%")
    plt.colorbar(im1, ax=axes[0, 2], fraction=0.046, pad=0.02)

    im2 = axes[1, 0].imshow(disp_cuda, cmap="turbo", vmin=vmin, vmax=vmax)
    axes[1, 0].set_title(f"CUDA AD-Census SGM | MAE={m_cuda.disp_mae_px:.2f}px, Bad2={m_cuda.bad_2px_pct:.1f}%")
    plt.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.02)

    im3 = axes[1, 1].imshow(err_cpu, cmap="inferno", vmin=0, vmax=6.0)
    axes[1, 1].set_title(f"CPU Error Map | E={m_cpu.mean_energy_per_pixel:.4f}/px")
    plt.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.02)

    im4 = axes[1, 2].imshow(err_cuda, cmap="inferno", vmin=0, vmax=6.0)
    axes[1, 2].set_title(f"CUDA Error Map | E={m_cuda.mean_energy_per_pixel:.4f}/px")
    plt.colorbar(im4, ax=axes[1, 2], fraction=0.046, pad=0.02)

    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((root / "configs" / "datasets.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    out_dir = root / "outputs" / "phase3_cpu_cuda"
    out_dir.mkdir(parents=True, exist_ok=True)

    target_w = int(ds_cfg["target_width"])

    # 1. Validate stereo rectification on Motorcycle-imperfect
    rect_cfg = ds_cfg["rectification_validation_scene"]
    imp_dir = root / rect_cfg["dir"]
    imp_l = cv2.imread(str(imp_dir / rect_cfg["left"]), cv2.IMREAD_COLOR)
    imp_r = cv2.imread(str(imp_dir / rect_cfg["right"]), cv2.IMREAD_COLOR)
    h0, w0 = imp_l.shape[:2]
    sc = target_w / float(w0)
    imp_l_s = cv2.resize(imp_l, (target_w, int(round(h0 * sc))), interpolation=cv2.INTER_AREA)
    imp_r_s = cv2.resize(imp_r, (target_w, int(round(h0 * sc))), interpolation=cv2.INTER_AREA)
    l_rect, r_rect, _, _, dy_before, dy_after = rectify_uncalibrated_pair(imp_l_s, imp_r_s)
    print(f"[Rectification Check] Motorcycle-imperfect: median |dy| before={dy_before:.3f}px -> after={dy_after:.3f}px")
    save_epipolar_overlay(
        imp_l_s, imp_r_s,
        f"Motorcycle-imperfect BEFORE Rectification (median |dy| = {dy_before:.3f} px)",
        out_dir / "rectification_before.png",
    )
    save_epipolar_overlay(
        l_rect, r_rect,
        f"Motorcycle-imperfect AFTER Hartley Rectification (median |dy| = {dy_after:.3f} px)",
        out_dir / "rectification_after.png",
    )

    # 2. Benchmark CPU vs CUDA across all 3 selected scenes
    summary = {
        "rectification_validation": {
            "scene": "Motorcycle-imperfect",
            "median_dy_before_px": round(dy_before, 4),
            "median_dy_after_px": round(dy_after, 4),
        },
        "scenes": {},
    }

    cv_p = exp_cfg["cost_volume"]
    en_p = exp_cfg["energy"]
    cpu_p = exp_cfg["cpu_sgbm"]
    cuda_p = exp_cfg["cuda_sgm"]

    for sc_entry in ds_cfg["scenes"]:
        sid = sc_entry["id"]
        print(f"\n=== Processing Scene: {sid} ===")
        scene = load_and_preprocess_scene(
            scene_id=sid,
            dataset=sc_entry["dataset"],
            scene_dir=root / sc_entry["dir"],
            target_width=target_w,
            left_name=sc_entry["left"],
            right_name=sc_entry["right"],
            disp_name=sc_entry["disp_gt"],
            calib_name=sc_entry["calib"],
            baseline_unit=sc_entry["baseline_unit"],
        )
        H, W = scene.left_rect.shape[:2]
        print(
            f"  Resolution: {W}x{H}, num_disp={scene.num_disp}, "
            f"epi |dy|={scene.epipolar_after_dy:.3f}px ({scene.epipolar_matches} matches)"
        )
        save_epipolar_overlay(
            scene.left_rect, scene.right_rect,
            f"{sid} Rectified Stereo Pair ({W}x{H}, median |dy|={scene.epipolar_after_dy:.3f} px)",
            out_dir / f"{sid}_epipolar.png",
        )

        # Common cost volume computed on BOTH CPU (for apples-to-apples cost speedup!) & CUDA
        cost_cuda, _, gpu_cost_ms, gpu_cost_vram = compute_cost_volume_cuda(
            scene.left_rect, scene.right_rect, scene.num_disp, **cv_p
        )
        cost_cpu, cpu_cost_ms = compute_cost_volume_cpu_reference(
            scene.left_rect, scene.right_rect, scene.num_disp, **cv_p
        )
        cost_diff = float(np.mean(np.abs(cost_cpu - cost_cuda)))
        cost_speedup = cpu_cost_ms / max(gpu_cost_ms, 1e-3)
        print(
            f"  AD-Census Cost Volume: CPU={cpu_cost_ms:.1f}ms vs CUDA={gpu_cost_ms:.2f}ms "
            f"({cost_speedup:.1f}x speedup, mean abs diff={cost_diff:.2e})"
        )

        # Approach A: CPU StereoSGBM
        res_cpu = run_cpu_sgbm(scene.left_rect, scene.right_rect, scene.num_disp, **cpu_p)
        m_cpu = evaluate_disparity_map(
            "CPU_StereoSGBM", sid, res_cpu.disparity, scene.disp_gt,
            cost_cuda, scene.left_rect, scene.calib,
            lam_pixel=en_p["lam_pixel"], tau_smooth=en_p["tau_smooth_pixel"], sigma_color=en_p["sigma_color_pixel"],
        )

        # Approach B: Native CUDA AD-Census 8-dir SGM
        res_cuda = run_cuda_sgm(
            scene.left_rect, scene.right_rect, scene.num_disp,
            **cv_p, **cuda_p, warmup=(sid == ds_cfg["scenes"][0]["id"]),
        )
        m_cuda = evaluate_disparity_map(
            "CUDA_AD_Census_SGM", sid, res_cuda.disparity, scene.disp_gt,
            cost_cuda, scene.left_rect, scene.calib,
            lam_pixel=en_p["lam_pixel"], tau_smooth=en_p["tau_smooth_pixel"], sigma_color=en_p["sigma_color_pixel"],
        )

        print(
            f"  [CPU StereoSGBM]     MAE={m_cpu.disp_mae_px:.3f}px | Bad2={m_cpu.bad_2px_pct:.2f}% | "
            f"DepthMAE={m_cpu.depth_mae_m:.4f}m | E={m_cpu.mean_energy_per_pixel:.4f}/px | "
            f"Time={res_cpu.timings_ms['total_ms']:.1f}ms"
        )
        print(
            f"  [CUDA AD-Census SGM] MAE={m_cuda.disp_mae_px:.3f}px | Bad2={m_cuda.bad_2px_pct:.2f}% | "
            f"DepthMAE={m_cuda.depth_mae_m:.4f}m | E={m_cuda.mean_energy_per_pixel:.4f}/px | "
            f"GPU={res_cuda.extra['gpu_kernel_total_ms']:.1f}ms (wall={res_cuda.timings_ms['total_ms']:.1f}ms, "
            f"VRAM={res_cuda.extra['peak_alloc_vram_mb']:.1f}MB)"
        )

        # Save disparity maps and visual figure
        np.save(out_dir / f"{sid}_disp_cpu.npy", res_cpu.disparity)
        np.save(out_dir / f"{sid}_disp_cuda.npy", res_cuda.disparity)
        save_cpu_cuda_comparison_plot(
            sid, scene.left_rect, scene.disp_gt, res_cpu.disparity, res_cuda.disparity,
            m_cpu, m_cuda, out_dir / f"{sid}_cpu_vs_cuda.png",
        )

        summary["scenes"][sid] = {
            "resolution": [W, H],
            "num_disp": scene.num_disp,
            "epipolar_dy_px": round(scene.epipolar_after_dy, 4),
            "cost_volume_benchmark": {
                "cpu_ms": round(cpu_cost_ms, 2),
                "cuda_kernel_ms": round(gpu_cost_ms, 2),
                "speedup_x": round(cost_speedup, 2),
                "mean_abs_diff": cost_diff,
                "cuda_vram_mb": round(gpu_cost_vram, 2),
            },
            "cpu_sgbm": {"metrics": m_cpu.to_dict(), "timings_ms": res_cpu.timings_ms, "extra": res_cpu.extra},
            "cuda_sgm": {"metrics": m_cuda.to_dict(), "timings_ms": res_cuda.timings_ms, "extra": res_cuda.extra},
        }

    (out_dir / "phase3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 3 summary to {out_dir / 'phase3_summary.json'}")


if __name__ == "__main__":
    main()
