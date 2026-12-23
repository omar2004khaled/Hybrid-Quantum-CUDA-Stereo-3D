"""Phase 7: Generate final 6-way disparity/depth/error comparisons, dense RGB 3D point clouds &
discontinuity-aware meshes, 4-angle (Front/Side/Elevated/Oblique) 3D renders, side-by-side 3D
comparisons, 3D Chamfer geometric audits, consolidated CSV/JSON tables, and presentation figures.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stereo_qaoa.evaluation.metrics_v2 import evaluate_disparity_extended
from stereo_qaoa.pipeline.cuda_backend import compute_cost_volume_cuda
from stereo_qaoa.pipeline.preprocess import load_and_preprocess_scene
from stereo_qaoa.viz.recon_3d import build_3d_reconstruction
from stereo_qaoa.viz.viz_v2 import (
    compute_3d_chamfer_vs_gt,
    render_4_angle_3d_views,
    save_6way_depth_comparison,
    save_6way_disparity_and_error_comparison,
    save_side_by_side_3d_comparison,
)


def make_presentation_charts(
    df: pd.DataFrame,
    geom_df: pd.DataFrame,
    v1_audit: dict,
    qpu_sum: dict,
    out_pres: Path,
) -> None:
    out_pres.mkdir(parents=True, exist_ok=True)
    scenes = list(dict.fromkeys(df["scene_id"]))
    methods = list(dict.fromkeys(df["method"]))
    palette = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974", "#1F9E89"]

    # Fig 1: v1 Baseline (221q) vs v2 Upgraded Real IBM QPU Breakthrough on Motorcycle
    mc_v2_qpu = df[(df["scene_id"] == "Motorcycle") & (df["method"].str.contains("IBM_QPU"))]
    mc_cuda = df[(df["scene_id"] == "Motorcycle") & (df["method"] == "CUDA_AD_Census_SGM")]
    mc_cpu = df[(df["scene_id"] == "Motorcycle") & (df["method"] == "CPU_StereoSGBM")]
    if len(mc_v2_qpu) > 0 and len(mc_cuda) > 0:
        v1_qpu_m = v1_audit["metrics_and_masks"]["recomputed_metrics"]["Hybrid_IBM_QPU_ibm_kingston"]
        v1_qpu_g = v1_audit["geometry_3d"]["Hybrid_IBM_QPU"]
        v2_qpu_r = mc_v2_qpu.iloc[0]
        v2_qpu_g = geom_df[(geom_df["scene_id"] == "Motorcycle") & (geom_df["method"] == "v2_IBM_QPU")].iloc[0]

        labels = ["v1 QPU\n(221 regs)", "v2 QPU\n(Hierarchical)", "CPU\nStereoSGBM", "CUDA\nAD-Census SGM"]
        colors = ["#D95F02", "#1F9E89", "#4C72B0", "#55A868"]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150)

        mae_vals = [v1_qpu_m["mae_all_px"], v2_qpu_r["disp_mae_px"], mc_cpu.iloc[0]["disp_mae_px"], mc_cuda.iloc[0]["disp_mae_px"]]
        bad2_vals = [v1_qpu_m["bad_2px_pct"], v2_qpu_r["bad_2px_pct"], mc_cpu.iloc[0]["bad_2px_pct"], mc_cuda.iloc[0]["bad_2px_pct"]]
        ch_vals = [
            v1_qpu_g["chamfer_l1_mm"],
            v2_qpu_g["chamfer_l1_mm"],
            geom_df[(geom_df["scene_id"] == "Motorcycle") & (geom_df["method"] == "CPU")].iloc[0]["chamfer_l1_mm"],
            geom_df[(geom_df["scene_id"] == "Motorcycle") & (geom_df["method"] == "CUDA")].iloc[0]["chamfer_l1_mm"],
        ]
        for ax, vals, title, unit in [
            (axes[0], mae_vals, "Disparity MAE (px, lower better)", "px"),
            (axes[1], bad2_vals, "Bad-2px Error (%, lower better)", "%"),
            (axes[2], ch_vals, "3D Chamfer Distance vs GT (mm, lower better)", "mm"),
        ]:
            bars = ax.bar(labels, vals, color=colors, width=0.58)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.02, f"{v:.2f} {unit}", ha="center", va="bottom", fontsize=9, fontweight="bold")
            ax.set_title(title, fontweight="bold", fontsize=10.5)
            ax.set_ylim(top=max(vals) * 1.22)
            ax.grid(axis="y", alpha=0.3)
        plt.suptitle("Motorcycle Baseline Upgrade: v1 (221 regions) vs. v2 Hierarchical Real IBM QPU", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(out_pres / "fig1_v1_vs_v2_accuracy_breakthrough.png", bbox_inches="tight")
        plt.close(fig)

    # Fig 2: Multi-Scene 6-Way Accuracy & Depth Comparison across ALL Selected Scenes
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0), dpi=150)
    x = np.arange(len(scenes))
    w = 0.82 / max(len(methods), 1)
    lookup = {(r["scene_id"], r["method"]): r for _, r in df.iterrows()}

    for ax, (col, title) in zip(
        axes,
        [
            ("disp_mae_px", "Disparity MAE (px, lower better)"),
            ("bad_2px_pct", "Bad-2px Error (%, lower better)"),
            ("depth_mae_m", "Metric Depth MAE (m, lower better)"),
        ],
    ):
        for i, m in enumerate(methods):
            vals = [lookup.get((s, m), {}).get(col, np.nan) for s in scenes]
            off = (i - (len(methods) - 1) / 2.0) * w
            bars = ax.bar(x + off, vals, w * 0.92, label=m, color=palette[i % len(palette)])
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    fmt = f"{v:.3f}" if col == "depth_mae_m" else f"{v:.2f}"
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt, ha="center", va="bottom", fontsize=6.8, rotation=50)
        ax.set_xticks(x)
        ax.set_xticklabels(scenes, fontweight="bold")
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.set_ylim(top=ax.get_ylim()[1] * 1.2)
        ax.grid(axis="y", alpha=0.3)
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", ncol=min(len(methods), 6), bbox_to_anchor=(0.5, 1.07), fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_pres / "fig2_multi_scene_6way_accuracy.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Controlled Same-Representation QUBO Comparison (Classical SA vs Ideal QAOA vs Noisy QAOA vs Real IBM QPU)
    hyb_methods = [m for m in methods if "Hybrid" in m]
    if hyb_methods:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)
        w2 = 0.76 / len(hyb_methods)
        for ax, (col, title) in zip(
            axes,
            [
                ("fine_energy_final", "Final Controlled Fine-Scale MRF Energy E_fine (lower better)"),
                ("raw_mae_px", "Raw Unrefined Superpixel Disparity MAE (px, pre-CUDA-refine)"),
            ],
        ):
            for i, m in enumerate(hyb_methods):
                vals = [lookup.get((s, m), {}).get(col, np.nan) for s in scenes]
                off = (i - (len(hyb_methods) - 1) / 2.0) * w2
                bars = ax.bar(x + off, vals, w2 * 0.9, label=m, color=palette[(i + 2) % len(palette)])
                for b, v in zip(bars, vals):
                    if np.isfinite(v):
                        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=35)
            ax.set_xticks(x)
            ax.set_xticklabels(scenes, fontweight="bold")
            ax.set_title(title, fontweight="bold", fontsize=10)
            ax.set_ylim(top=ax.get_ylim()[1] * 1.18)
            ax.grid(axis="y", alpha=0.3)
        axes[0].legend(fontsize=8.5, loc="lower right")
        plt.suptitle("Controlled Apples-to-Apples QUBO Comparison (Identical Fine Superpixels & Objective)", fontsize=12.5, fontweight="bold")
        plt.tight_layout()
        fig.savefig(out_pres / "fig3_controlled_qubo_comparison.png", bbox_inches="tight")
        plt.close(fig)

    # Fig 4: Runtime Breakdown (log scale) + IBM QPU RU Budget Usage
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), dpi=150)
    for i, m in enumerate(methods):
        vals = [lookup.get((s, m), {}).get("wall_total_s", np.nan) for s in scenes]
        off = (i - (len(methods) - 1) / 2.0) * w
        axes[0].bar(x + off, vals, w * 0.9, label=m, color=palette[i % len(palette)])
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.05, 1800.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(scenes, fontweight="bold")
    axes[0].set_ylabel("End-to-End Wall Time (s, log scale)")
    axes[0].set_title("End-to-End Runtime (Including Cloud Queue for QPU)", fontweight="bold")
    axes[0].grid(axis="y", which="both", alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="upper center", ncol=2, framealpha=0.92)

    # Right panel: Real IBM RU consumption per scene vs remaining monthly budget
    if qpu_sum and qpu_sum.get("scenes"):
        probe_path = out_pres.parents[0] / "v2_ibm_qpu" / "v2_preflight_probe.json"
        probe_ru = 0.0
        if probe_path.exists():
            pr = json.loads(probe_path.read_text(encoding="utf-8"))
            probe_ru = float((pr.get("qpu_job") or {}).get("actual_ru") or 0.0)
        ru_labels = ["v1 Baseline\n+ v2 Probe"]
        ru_vals = [0.425919 + probe_ru]
        for s_id, s_rec in qpu_sum["scenes"].items():
            ru_labels.append(f"v2 {s_id}\n({s_rec['fine_regions'][0]} fine)")
            ru_vals.append(float(s_rec.get("total_actual_ru", 0.0)))
        rem_ru = float((qpu_sum.get("usage_latest") or {}).get("usage_remaining_ru", max(0.0, 10.0 - sum(ru_vals))))
        ru_labels.append("Remaining\nReserve")
        ru_vals.append(rem_ru)
        bar_cols = ["#D95F02"] + ["#1F9E89"] * len(qpu_sum["scenes"]) + ["#B0BEC5"]
        bars = axes[1].bar(ru_labels, ru_vals, color=bar_cols, width=0.58)
        for b, v in zip(bars, ru_vals):
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12, f"{v:.3f} RU", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        axes[1].set_ylabel("IBM Quantum Resource Units (RUs, limit = 10.0)")
        axes[1].set_title("Actual IBM Open Plan RU Budget Consumption (Total = 10.0 RUs)", fontweight="bold")
        axes[1].set_ylim(0, max(ru_vals) * 1.24)
        axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_pres / "fig4_runtime_and_ibm_ru_budget.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((root / "configs/datasets_v2.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs/experiments.yaml").read_text(encoding="utf-8"))

    sim_dir = root / "outputs/v2_sim"
    qpu_dir = root / "outputs/v2_ibm_qpu"
    out_bench = root / "outputs/v2_benchmarks"
    out_3d = root / "outputs/v2_recon_3d"
    out_pres = root / "outputs/v2_presentation"
    for d in (out_bench, out_3d, out_pres):
        d.mkdir(parents=True, exist_ok=True)

    sim_sum = json.loads((sim_dir / "v2_sim_summary.json").read_text(encoding="utf-8"))
    qpu_sum_path = qpu_dir / "v2_ibm_qpu_summary.json"
    qpu_sum = json.loads(qpu_sum_path.read_text(encoding="utf-8")) if qpu_sum_path.exists() else {"scenes": {}}
    v1_audit = json.loads((root / "outputs/v2_audit/forensic_audit.json").read_text(encoding="utf-8"))

    cv_p = exp_cfg["cost_volume"]
    en_p = exp_cfg["energy"]
    target_w = int(ds_cfg["target_width"])

    bench_rows = []
    geom_rows = []

    for sc in ds_cfg["scenes"]:
        sid = sc["id"]
        if sid not in sim_sum.get("scenes", {}):
            continue
        print(f"\n=== Phase 7 Final Visuals & 3D Reconstruction: {sid} ===")
        scene = load_and_preprocess_scene(
            sid, sc["dataset"], root / sc["dir"], target_w,
            sc["left"], sc["right"], sc["disp_gt"], sc["calib"], sc["baseline_unit"],
        )
        cost_L, _, _, _ = compute_cost_volume_cuda(scene.left_rect, scene.right_rect, scene.num_disp, **cv_p)
        s_sim = sim_sum["scenes"][sid]
        has_qpu = sid in qpu_sum.get("scenes", {}) and (qpu_dir / f"{sid}_disp_v2_ibm_qpu_refined.npy").exists()

        entries = [
            ("CPU_StereoSGBM", "CPU", np.load(sim_dir / f"{sid}_disp_cpu.npy"), s_sim["cpu_sgbm"], None),
            ("CUDA_AD_Census_SGM", "CUDA", np.load(sim_dir / f"{sid}_disp_cuda.npy"), s_sim["cuda_sgm"], None),
            ("v2_Hybrid_ClassicalSA", "v2_SA", np.load(sim_dir / f"{sid}_disp_v2_classical_sa_refined.npy"), s_sim["v2_classical_sa"], s_sim["v2_classical_sa"]["metrics_raw"]),
            ("v2_Hybrid_QAOA_IdealSim", "v2_Ideal", np.load(sim_dir / f"{sid}_disp_v2_qaoa_ideal_refined.npy"), s_sim["v2_qaoa_ideal"], s_sim["v2_qaoa_ideal"]["metrics_raw"]),
            ("v2_Hybrid_QAOA_NoisySim", "v2_Noisy", np.load(sim_dir / f"{sid}_disp_v2_qaoa_noisy_refined.npy"), s_sim["v2_qaoa_noisy"], s_sim["v2_qaoa_noisy"]["metrics_raw"]),
        ]
        if has_qpu:
            s_qpu = qpu_sum["scenes"][sid]
            entries.append((
                f"v2_Hybrid_IBM_QPU_{s_qpu['backend']}",
                "v2_IBM_QPU",
                np.load(qpu_dir / f"{sid}_disp_v2_ibm_qpu_refined.npy"),
                s_qpu,
                s_qpu["metrics_raw"],
            ))

        # Ground Truth 3D cloud reference
        gt_st = build_3d_reconstruction(
            sid, "GroundTruth", scene.left_rect, scene.disp_gt, scene.calib, out_3d, export_html=False
        )
        gt_ply = Path(gt_st.ply_pointcloud_path)

        method_disps = {}
        method_mets = {}
        ply_compare = {"Ground Truth": gt_ply}
        chamfer_compare = {}

        for mname, tag, dmap, rec, raw_m in entries:
            met = evaluate_disparity_extended(
                mname, sid, dmap, scene.disp_gt, cost_L, scene.left_rect, scene.calib,
                en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"],
            )
            tim = rec.get("timings_ms", {})
            row = {
                **met.to_dict(),
                "raw_mae_px": raw_m["disp_mae_px"] if raw_m else None,
                "raw_bad2_pct": raw_m["bad_2px_pct"] if raw_m else None,
                "fine_regions": rec["fine_regions"][0] if "fine_regions" in rec else None,
                "fine_energy_init": rec.get("fine_energy_init"),
                "fine_energy_final": rec.get("fine_energy_final"),
                "wall_total_s": round(float(tim.get("total_ms", 0.0)) / 1000.0, 3),
                "opt_time_s": round(float(tim.get("optimization_ms", 0.0)) / 1000.0, 3),
                "qpu_billed_s": rec.get("total_qpu_billed_s", 0.0),
                "qpu_active_s": rec.get("total_qpu_active_s", 0.0),
                "queue_wait_s": rec.get("total_queue_wait_s", 0.0),
                "transpile_s": rec.get("total_transpile_s", 0.0),
                "actual_ru": rec.get("total_actual_ru", 0.0),
                "peak_vram_mb": (rec.get("extra") or {}).get("peak_alloc_vram_mb"),
            }
            bench_rows.append(row)

            # Visual dashboard panels: include all 5 non-SA methods (CPU, CUDA, Ideal, Noisy, QPU)
            if tag in ("CPU", "CUDA", "v2_Ideal", "v2_Noisy", "v2_IBM_QPU"):
                short_lbl = {
                    "CPU": "CPU StereoSGBM",
                    "CUDA": "CUDA AD-Census SGM",
                    "v2_Ideal": "v2 Ideal QAOA Sim",
                    "v2_Noisy": "v2 Noisy QAOA Sim",
                    "v2_IBM_QPU": f"v2 REAL IBM QPU ({rec.get('backend', 'Heron')})",
                }[tag]
                method_disps[short_lbl] = dmap
                method_mets[short_lbl] = met.to_dict()

            # Build full dense 3D point clouds & meshes for CPU, CUDA, Ideal QAOA, and Real IBM QPU
            if tag in ("CPU", "CUDA", "v2_Ideal", "v2_IBM_QPU"):
                st = build_3d_reconstruction(
                    sid, tag, scene.left_rect, dmap, scene.calib, out_3d,
                    export_html=(tag in ("CUDA", "v2_IBM_QPU")),
                )
                ply_p = Path(st.ply_pointcloud_path)
                ch = compute_3d_chamfer_vs_gt(ply_p, gt_ply)
                geom_rows.append({
                    "scene_id": sid,
                    "method": tag,
                    "mesh_triangles": st.num_mesh_triangles,
                    "gpu_backproject_ms": st.backproject_gpu_ms,
                    **ch,
                })
                nice_3d = {"CPU": "CPU StereoSGBM", "CUDA": "CUDA SGM", "v2_Ideal": "v2 Ideal QAOA", "v2_IBM_QPU": "v2 REAL IBM QPU"}[tag]
                ply_compare[nice_3d] = ply_p
                chamfer_compare[nice_3d] = ch

                # Dedicated 4-angle (Front, Side, Elevated, Oblique) renders for CUDA and Real IBM QPU
                if tag in ("CUDA", "v2_IBM_QPU"):
                    pcd_tmp = o3d.io.read_point_cloud(str(ply_p))
                    render_4_angle_3d_views(
                        np.asarray(pcd_tmp.points),
                        np.asarray(pcd_tmp.colors),
                        f"{sid} — {nice_3d} ({len(pcd_tmp.points):,} pts | Chamfer={ch['chamfer_l1_mm']:.1f} mm)",
                        out_3d / f"{sid}_{tag}_4views.png",
                    )
                print(
                    f"  [3D {tag:10s}] pts={ch['clean_points']:,} | tris={st.num_mesh_triangles:,} | "
                    f"med_err={ch['median_3d_err_mm']:.1f}mm | Chamfer={ch['chamfer_l1_mm']:.1f}mm | <50mm={ch['pct_within_50mm']:.1f}%"
                )

        # Save Input & Rectified Epipolar Stereo Pair, 6-way Depth, Disparity+Error, and Side-by-Side 3D
        import cv2
        fig_pair, ax_pair = plt.subplots(1, 3, figsize=(16.5, 4.4), dpi=140)
        ax_pair[0].imshow(cv2.cvtColor(scene.left_rect, cv2.COLOR_BGR2RGB))
        ax_pair[0].set_title(f"{sid} — Left Rectified ({scene.left_rect.shape[1]}x{scene.left_rect.shape[0]})", fontsize=10, fontweight="bold")
        ax_pair[1].imshow(cv2.cvtColor(scene.right_rect, cv2.COLOR_BGR2RGB))
        ax_pair[1].set_title(f"{sid} — Right Rectified (D={scene.num_disp})", fontsize=10, fontweight="bold")
        comb = np.hstack([cv2.cvtColor(scene.left_rect, cv2.COLOR_BGR2RGB), cv2.cvtColor(scene.right_rect, cv2.COLOR_BGR2RGB)])
        ax_pair[2].imshow(comb)
        for yline in np.linspace(30, comb.shape[0] - 30, 10):
            ax_pair[2].axhline(yline, color="lime", linewidth=0.7, alpha=0.8)
        ax_pair[2].set_title(
            f"Epipolar Alignment (median |dy| = {scene.epipolar_after_dy:.3f} px, {scene.epipolar_matches} matches)",
            fontsize=9.5, fontweight="bold",
        )
        for a in ax_pair:
            a.axis("off")
        plt.tight_layout()
        fig_pair.savefig(out_bench / f"{sid}_input_rectified_pair.png", bbox_inches="tight")
        plt.close(fig_pair)

        save_6way_depth_comparison(sid, scene.left_rect, scene.disp_gt, method_disps, method_mets, scene.calib, out_bench / f"{sid}_6way_depth_comparison.png")
        save_6way_disparity_and_error_comparison(sid, scene.left_rect, scene.disp_gt, method_disps, method_mets, out_bench / f"{sid}_6way_disparity_error.png")
        save_side_by_side_3d_comparison(sid, ply_compare, chamfer_compare, out_bench / f"{sid}_side_by_side_3d.png")

    df = pd.DataFrame(bench_rows)
    geom_df = pd.DataFrame(geom_rows)
    df.to_csv(out_bench / "v2_full_benchmark_table.csv", index=False)
    geom_df.to_csv(out_bench / "v2_3d_geometry_audit.csv", index=False)
    (out_bench / "v2_full_benchmark_summary.json").write_text(
        json.dumps({"benchmarks": bench_rows, "geometry_3d": geom_rows}, indent=2),
        encoding="utf-8",
    )
    make_presentation_charts(df, geom_df, v1_audit, qpu_sum, out_pres)
    print(f"\nSaved all Phase 7 benchmarks, 3D reconstructions, and presentation charts to {out_bench}, {out_3d}, {out_pres}")


if __name__ == "__main__":
    main()
