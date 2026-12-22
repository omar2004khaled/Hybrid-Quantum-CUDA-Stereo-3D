"""Publication-quality 2D disparity, error, depth, and benchmark comparison plots."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_scene_full_comparison_grid(
    scene_id: str,
    left_bgr: np.ndarray,
    disp_gt: Optional[np.ndarray],
    disp_map_dict: dict[str, np.ndarray],
    metrics_dict: dict[str, dict],
    calib,
    out_path: Path,
) -> None:
    """Create a comprehensive multi-row visual dashboard:
    Row 1: Left Rectified, GT Disparity, Depth Map (CUDA), Depth Map (Hybrid QPU)
    Row 2: Disparity maps for CPU, CUDA, Hybrid Classical/Sim, Hybrid IBM QPU
    Row 3: Absolute error maps (0..6 px) for each method
    """
    methods = list(disp_map_dict.keys())
    n_cols = max(len(methods), 4)

    if disp_gt is not None and np.isfinite(disp_gt).any():
        vmin = float(np.nanpercentile(disp_gt, 2))
        vmax = float(np.nanpercentile(disp_gt, 98))
    else:
        all_d = np.concatenate([d.ravel() for d in disp_map_dict.values()])
        vmin, vmax = float(np.nanpercentile(all_d, 2)), float(np.nanpercentile(all_d, 98))

    fig, axes = plt.subplots(3, n_cols, figsize=(4.4 * n_cols, 10.5), dpi=150)

    # Row 0: Reference + Depth maps
    axes[0, 0].imshow(cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title(f"{scene_id} — Left Rectified", fontweight="bold", fontsize=10)

    if disp_gt is not None:
        im_gt = axes[0, 1].imshow(disp_gt, cmap="turbo", vmin=vmin, vmax=vmax)
        axes[0, 1].set_title("Ground Truth Disparity (px)", fontweight="bold", fontsize=10)
        plt.colorbar(im_gt, ax=axes[0, 1], fraction=0.046, pad=0.02)

    # Depth maps of CUDA and main Hybrid method (prefer Real IBM QPU when available!)
    depth_keys = []
    for pref in ("CUDA_AD", "QPU", "Ideal"):
        for k in methods:
            if pref in k and k not in depth_keys:
                depth_keys.append(k)
                break
        if len(depth_keys) >= 2:
            break
    for j, k in enumerate(depth_keys):
        if 2 + j >= n_cols:
            break
        depth_m = calib.disparity_to_depth(disp_map_dict[k])
        d_lo, d_hi = float(np.nanpercentile(depth_m, 3)), float(np.nanpercentile(depth_m, 97))
        im_z = axes[0, 2 + j].imshow(depth_m, cmap="viridis_r", vmin=d_lo, vmax=d_hi)
        axes[0, 2 + j].set_title(f"Depth Map (m) — {k}", fontsize=9.5)
        plt.colorbar(im_z, ax=axes[0, 2 + j], fraction=0.046, pad=0.02)

    # Row 1: Disparity maps; Row 2: Error maps
    for j, mname in enumerate(methods):
        dmap = disp_map_dict[mname]
        met = metrics_dict.get(mname, {})
        mae = met.get("disp_mae_px", float("nan"))
        bad2 = met.get("bad_2px_pct", float("nan"))
        epp = met.get("mean_energy_per_pixel", float("nan"))

        im_d = axes[1, j].imshow(dmap, cmap="turbo", vmin=vmin, vmax=vmax)
        axes[1, j].set_title(f"{mname}\nMAE={mae:.2f}px | Bad2={bad2:.1f}%", fontsize=9.5, fontweight="bold")
        plt.colorbar(im_d, ax=axes[1, j], fraction=0.046, pad=0.02)

        if disp_gt is not None:
            err = np.where(np.isfinite(disp_gt), np.abs(dmap - disp_gt), np.nan)
            im_e = axes[2, j].imshow(err, cmap="inferno", vmin=0.0, vmax=6.0)
            axes[2, j].set_title(f"Abs Error (px) | E={epp:.4f}/px", fontsize=9.5)
            plt.colorbar(im_e, ax=axes[2, j], fraction=0.046, pad=0.02)

    for ax in axes.ravel():
        ax.axis("off")

    plt.suptitle(f"{scene_id} — CPU vs. CUDA vs. Hybrid Quantum Stereo Comparison", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_benchmark_charts(benchmark_records: list[dict], out_dir: Path) -> None:
    """Generate clean grouped bar charts for MAE, Bad-2px%, MRF Energy, and Runtime Breakdown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = list(dict.fromkeys(r["scene_id"] for r in benchmark_records))
    methods = list(dict.fromkeys(r["method"] for r in benchmark_records))

    lookup = {(r["scene_id"], r["method"]): r for r in benchmark_records}
    x = np.arange(len(scenes))
    width = 0.8 / max(len(methods), 1)
    palette = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974", "#64B5CD"]

    # 1. Accuracy & Energy 3-panel chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)
    panels = [
        ("disp_mae_px", "Disparity MAE (px, lower is better)"),
        ("bad_2px_pct", "Bad-2px Error (%, lower is better)"),
        ("mean_energy_per_pixel", "Unified MRF Energy / px (lower is better)"),
    ]
    for ax, (key, ylabel) in zip(axes, panels):
        for i, m in enumerate(methods):
            vals = [lookup.get((s, m), {}).get(key, np.nan) for s in scenes]
            offset = (i - (len(methods) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width * 0.92, label=m, color=palette[i % len(palette)])
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    fmt = f"{v:.3f}" if key == "mean_energy_per_pixel" else f"{v:.2f}"
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt,
                            ha="center", va="bottom", fontsize=7, rotation=45)
        ax.set_xticks(x)
        ax.set_xticklabels(scenes, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(methods), 5), bbox_to_anchor=(0.5, 1.07), fontsize=9)
    plt.tight_layout()
    fig.savefig(out_dir / "benchmark_accuracy_and_energy.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Stacked Runtime Breakdown chart (log scale)
    fig, ax = plt.subplots(figsize=(11, 5.0), dpi=150)
    for i, m in enumerate(methods):
        vals = [lookup.get((s, m), {}).get("total_ms", np.nan) / 1000.0 for s in scenes]
        offset = (i - (len(methods) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width * 0.92, label=m, color=palette[i % len(palette)])
        for b, v in zip(bars, vals):
            if np.isfinite(v) and v > 0:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.06, f"{v:.2f}s",
                        ha="center", va="bottom", fontsize=7.5, rotation=35)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(scenes, fontweight="bold")
    ax.set_ylabel("Total Wall Runtime (seconds, log scale)")
    ax.set_title("End-to-End Runtime Comparison (Including QPU Queue/Communication Overhead)", fontweight="bold")
    ax.set_ylim(top=max(120.0, ax.get_ylim()[1] * 1.4))
    ax.grid(axis="y", which="both", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5, framealpha=0.92)
    plt.tight_layout()
    fig.savefig(out_dir / "benchmark_runtime_log.png", bbox_inches="tight")
    plt.close(fig)
