"""Phase 6 & Consolidation: Merge Phase 3 shards, produce final_audit/final_benchmark_results.csv,
compile the complete 12-stage runtime & resource ledger, copy key disparity/depth/4-angle sheets into
final_audit/final_visual_results/, and render summary ablation/CI & 12-stage runtime charts.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "final_audit" / "data"
    vis_dir = root / "final_audit" / "final_visual_results"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # 1. Merge Phase 3 shard1 + shard2 into unified phase3_accuracy_and_stats.json
    s1 = json.loads((data_dir / "phase3_accuracy_and_stats_shard1.json").read_text(encoding="utf-8"))
    s2 = json.loads((data_dir / "phase3_accuracy_and_stats_shard2.json").read_text(encoding="utf-8"))
    recalc_rows = s1["recalculated_metrics"] + s2["recalculated_metrics"]
    merged_p3 = {
        "recalculation_max_abs_diff_mae": max(s1["recalculation_max_abs_diff_mae"], s2["recalculation_max_abs_diff_mae"]),
        "recalculation_max_abs_diff_bad2": max(s1["recalculation_max_abs_diff_bad2"], s2["recalculation_max_abs_diff_bad2"]),
        "recalculation_max_abs_diff_depth": max(s1["recalculation_max_abs_diff_depth"], s2["recalculation_max_abs_diff_depth"]),
        "recalculated_metrics": recalc_rows,
        "mask_audit": {**s1["mask_audit"], **s2["mask_audit"]},
        "multi_seed_results": {**s1["multi_seed_results"], **s2["multi_seed_results"]},
        "paired_statistical_tests": {**s1["paired_statistical_tests"], **s2["paired_statistical_tests"]},
    }
    (data_dir / "phase3_accuracy_and_stats.json").write_text(json.dumps(merged_p3, indent=2), encoding="utf-8")
    pd.DataFrame(recalc_rows).to_csv(data_dir / "phase3_recalculated_metrics.csv", index=False)

    # 2. Load all audited phase JSONs to build authoritative final_audit/final_benchmark_results.csv
    p1 = json.loads((data_dir / "phase1_quantum_audit.json").read_text(encoding="utf-8"))
    p2 = json.loads((data_dir / "phase2_cuda_audit.json").read_text(encoding="utf-8"))
    p4 = json.loads((data_dir / "phase4_ablation_and_phase7_diag.json").read_text(encoding="utf-8"))
    p5 = json.loads((data_dir / "phase5_3d_audit.json").read_text(encoding="utf-8"))
    v2_sim = json.loads((root / "outputs/v2_sim/v2_sim_summary.json").read_text(encoding="utf-8"))
    v2_qpu = json.loads((root / "outputs/v2_ibm_qpu/v2_ibm_qpu_summary.json").read_text(encoding="utf-8"))

    g3d_map = {(r["scene_id"], r["method"]): r for r in p5["geometry_metrics"]}
    mesh_map = {(r["scene_id"], r["method"]): r for r in p5["mesh_topology"]}
    recalc_map = {(r["scene_id"], r["method"]): r for r in recalc_rows}

    scenes_order = ["Motorcycle", "Piano", "Adirondack", "Playtable"]
    method_defs = [
        ("CPU_StereoSGBM", "CPU", "cpu_sgbm"),
        ("CUDA_AD_Census_SGM", "CUDA", "cuda_sgm"),
        ("v2_Hybrid_ClassicalSA", None, "v2_classical_sa"),
        ("v2_Hybrid_QAOA_IdealSim", "v2_Ideal", "v2_qaoa_ideal"),
        ("v2_Hybrid_QAOA_NoisySim", None, "v2_qaoa_noisy"),
        ("v2_Hybrid_IBM_QPU_ibm_kingston", "v2_IBM_QPU", None),
    ]

    final_rows = []
    for sid in scenes_order:
        ms = merged_p3["multi_seed_results"][sid]
        p2s = p2["scenes"][sid]
        for mname, tag3d, sim_key in method_defs:
            rc = recalc_map[(sid, mname)]
            g3 = g3d_map.get((sid, tag3d), {}) if tag3d else {}
            mt = mesh_map.get((sid, tag3d), {}) if tag3d else {}
            rec = v2_sim["scenes"][sid][sim_key] if sim_key else v2_qpu["scenes"][sid]
            tim = rec.get("timings_ms", {})

            ms_mean, ms_std, ms_ci_lo, ms_ci_hi = None, None, None, None
            if mname == "v2_Hybrid_ClassicalSA":
                s_info = ms["classical_sa_10seeds"]["refined_mae_px"]
                ms_mean, ms_std, ms_ci_lo, ms_ci_hi = s_info["mean"], s_info["std"], s_info["ci95_lo"], s_info["ci95_hi"]
            elif mname == "v2_Hybrid_QAOA_IdealSim":
                s_info = ms["qaoa_ideal_512_10seeds"]["refined_mae_px"]
                ms_mean, ms_std, ms_ci_lo, ms_ci_hi = s_info["mean"], s_info["std"], s_info["ci95_lo"], s_info["ci95_hi"]
            elif mname == "v2_Hybrid_QAOA_NoisySim":
                s_info = ms["qaoa_noisy_256_3seeds"]["refined_mae_px"]
                ms_mean, ms_std, ms_ci_lo, ms_ci_hi = s_info["mean"], s_info["std"], s_info["ci95_lo"], s_info["ci95_hi"]

            # Use contention-free synchronized Phase 2 timings for CPU & CUDA
            if mname == "CPU_StereoSGBM":
                wall_s = round(p2s["end_to_end_classical_stereo"]["cpu_sgbm_wall"]["mean_ms"] / 1000.0, 4)
            elif mname == "CUDA_AD_Census_SGM":
                wall_s = round(p2s["end_to_end_classical_stereo"]["cuda_sgm_wall"]["median_ms"] / 1000.0, 4)
            else:
                wall_s = round(float(tim.get("total_ms", 0.0)) / 1000.0, 3)

            final_rows.append({
                "scene_id": sid,
                "method": mname,
                "verified_disp_mae_px": rc["recalc_mae_px"],
                "verified_disp_rmse_px": rc["recalc_rmse_px"],
                "verified_bad1_pct": rc["recalc_bad1_pct"],
                "verified_bad2_pct": rc["recalc_bad2_pct"],
                "verified_bad3_pct": rc["recalc_bad3_pct"],
                "verified_non_occ_mae_px": rc["recalc_non_occ_mae_px"],
                "verified_left_occ_mae_px": rc["recalc_left_occ_mae_px"],
                "verified_boundary_mae_px": rc["recalc_boundary_mae_px"],
                "verified_depth_mae_m": rc["recalc_depth_mae_m"],
                "gt_eval_pixels": rc["gt_eval_pixels"],
                "multiseed_mae_mean_px": ms_mean,
                "multiseed_mae_std_px": ms_std,
                "multiseed_mae_ci95_lo": ms_ci_lo,
                "multiseed_mae_ci95_hi": ms_ci_hi,
                "fine_mrf_energy_final": rec.get("fine_energy_final"),
                "points_3d": g3.get("num_points"),
                "mesh_triangles": mt.get("triangles"),
                "acc_median_3d_mm": g3.get("accuracy_median_mm"),
                "chamfer_l1_mm": g3.get("chamfer_l1_mm"),
                "fscore_10mm_pct": g3.get("fscore_10mm_pct"),
                "fscore_20mm_pct": g3.get("fscore_20mm_pct"),
                "fscore_50mm_pct": g3.get("fscore_50mm_pct"),
                "wall_time_s": wall_s,
                "qpu_billed_s": rec.get("total_qpu_billed_s", 0.0),
                "qpu_queue_wait_s": rec.get("total_queue_wait_s", 0.0),
                "transpile_s": rec.get("total_transpile_s", 0.0),
                "actual_ibm_ru": rec.get("total_actual_ru", 0.0),
                "peak_alloc_vram_mb": p2s["end_to_end_classical_stereo"]["peak_alloc_vram_mb"] if "CUDA" in mname else (p2s["hybrid_branch_cuda_audit_ms"]["dual_cost_vol_vram_mb"] if "Hybrid" in mname else 0.0),
            })

    final_df = pd.DataFrame(final_rows)
    final_df.to_csv(root / "final_audit" / "final_benchmark_results.csv", index=False)

    # 3. Copy authoritative per-scene disparity, depth, and 4-angle sheets into final_audit/final_visual_results/
    for sid in scenes_order:
        for src in [
            root / f"outputs/v2_benchmarks/{sid}_6way_depth_comparison.png",
            root / f"outputs/v2_benchmarks/{sid}_6way_disparity_error.png",
            root / f"outputs/v2_recon_3d/{sid}_CUDA_4views.png",
            root / f"outputs/v2_recon_3d/{sid}_v2_IBM_QPU_4views.png",
        ]:
            if src.exists():
                shutil.copy2(src, vis_dir / src.name)

    # 4. Executive Audit Chart 1: Controlled A-F Ablation & Multi-Seed 95% CI vs Real IBM QPU
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.2), dpi=150)
    x = np.arange(len(scenes_order))
    w = 0.14
    ab_cfgs = [
        ("A0_B0_FineLocalInit_NoMRF", "B0: Fine Init + Refine (No MRF)", "#8C8C8C"),
        ("A1_B1_CoarseProjInit_NoMRF", "B1: Coarse Init + Refine (No MRF)", "#BDBDBD"),
        ("G_Random1024_Control", "G: Random 1024 Control", "#CCB974"),
        ("F_Classical_SA", "F: Classical SA", "#C44E52"),
        ("C_Ideal_QAOA_512", "C: Ideal QAOA Sim", "#8172B3"),
        ("E_Real_IBM_QPU_1024", "E: REAL IBM QPU (ibm_kingston)", "#1F9E89"),
    ]
    for i, (ckey, clbl, col) in enumerate(ab_cfgs):
        vals = [p4["ablation_by_scene"][s]["configs"][ckey]["refined_mae_px"] for s in scenes_order]
        off = (i - (len(ab_cfgs) - 1) / 2.0) * w
        bars = axes[0].bar(x + off, vals, w * 0.92, label=clbl, color=col)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, rotation=55)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(scenes_order, fontweight="bold")
    axes[0].set_ylabel("Final Refined Disparity MAE (px, lower better)")
    axes[0].set_title("Phase 4 Controlled Ablation (Identical Init & Refinement)", fontweight="bold")
    axes[0].set_ylim(0, 4.35)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.6, loc="upper right", ncol=1)

    # Right panel: Multi-Seed Mean ± 95% CI (SA 10s, Ideal512 10s, Ideal1024 5s, Noisy256 3s) vs Single Real IBM QPU
    offsets = [-0.24, -0.08, 0.08, 0.24]
    stat_defs = [
        ("classical_sa_10seeds", "Classical SA (10 seeds, 95% CI)", "#C44E52", "o"),
        ("qaoa_ideal_512_10seeds", "Ideal QAOA 512sh (10 seeds, 95% CI)", "#8172B3", "s"),
        ("qaoa_ideal_1024_5seeds", "Ideal QAOA 1024sh (5 seeds, 95% CI)", "#4C72B0", "^"),
        ("qaoa_noisy_256_3seeds", "Noisy QAOA 256sh (3 seeds, 95% CI)", "#DD8452", "D"),
    ]
    for off, (skey, slbl, col, mk) in zip(offsets, stat_defs):
        means = [merged_p3["multi_seed_results"][s][skey]["refined_mae_px"]["mean"] for s in scenes_order]
        err_lo = [m - merged_p3["multi_seed_results"][s][skey]["refined_mae_px"]["ci95_lo"] for m, s in zip(means, scenes_order)]
        err_hi = [merged_p3["multi_seed_results"][s][skey]["refined_mae_px"]["ci95_hi"] - m for m, s in zip(means, scenes_order)]
        axes[1].errorbar(x + off, means, yerr=[err_lo, err_hi], fmt=mk, color=col, capsize=4, markersize=6.5, linewidth=1.8, label=slbl)
    qpu_vals = [merged_p3["multi_seed_results"][s]["real_qpu_1024_single_run"]["refined_mae_px"] for s in scenes_order]
    axes[1].scatter(x, qpu_vals, marker="*", s=220, color="#1F9E89", edgecolor="black", linewidth=0.7, zorder=10, label="REAL IBM QPU (1024sh, single run)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(scenes_order, fontweight="bold")
    axes[1].set_ylabel("Final Refined Disparity MAE (px)")
    axes[1].set_title("Phase 3 Multi-Seed 95% CIs vs. Live IBM QPU", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=7.8, loc="upper left")
    plt.tight_layout()
    fig.savefig(vis_dir / "summary_ablation_and_stats.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 5. Executive Audit Chart 2: Fair 12-Stage Separated Runtime Breakdown (Motorcycle Representative)
    mc_p2 = p2["scenes"]["Motorcycle"]
    mc_qpu = v2_qpu["scenes"]["Motorcycle"]
    stages_ms = {
        "1. CPU StereoSGBM\n(C++ Core Only)": mc_p2["end_to_end_classical_stereo"]["cpu_sgbm_opt_only"]["mean_ms"],
        "2. CPU StereoSGBM\n(+Python Fill Wall)": mc_p2["end_to_end_classical_stereo"]["cpu_sgbm_wall"]["mean_ms"],
        "3. CUDA AD-Census\n(GPU Kernel Only)": mc_p2["ad_census_identical_algorithm"]["cuda_gpu_kernel_only"]["mean_ms"],
        "4. CUDA AD-Census\n(Wall incl. PCIe)": mc_p2["ad_census_identical_algorithm"]["cuda_wall_incl_pcie"]["mean_ms"],
        "5. CUDA 8-Dir SGM\n(Median Full Wall)": mc_p2["end_to_end_classical_stereo"]["cuda_sgm_wall"]["median_ms"],
        "6. Hybrid GPU Stages\n(Cost+Reg+Ref+3D)": (
            mc_p2["hybrid_branch_cuda_audit_ms"]["dual_cost_vol_wall_incl_pcie_ms"]
            + mc_p2["hybrid_branch_cuda_audit_ms"]["region_agg_pure_wall_ms"]
            + mc_p2["hybrid_branch_cuda_audit_ms"]["guided_refine_wall_incl_pcie_ms"]
            + mc_p2["hybrid_branch_cuda_audit_ms"]["backproject_3d_wall_incl_pcie_ms"]
        ),
        "7. Hybrid CPU Prep\n(SLIC+LRC+Angles)": mc_qpu["timings_ms"]["preprocess_ms"] + mc_qpu["timings_ms"]["angle_opt_ms"],
        "8. Qiskit Transpile\n(138 ISA Circuits)": mc_qpu["total_transpile_s"] * 1000.0,
        "9. IBM Queue Wait\n(12 Jobs Total)": mc_qpu["total_queue_wait_s"] * 1000.0,
        "10. IBM Billed QPU\n(138 circs, 141k sh)": mc_qpu["total_qpu_billed_s"] * 1000.0,
        "11. Hybrid QPU Total\n(End-to-End Wall)": mc_qpu["timings_ms"]["total_ms"],
    }
    fig2, ax2 = plt.subplots(figsize=(13.5, 5.4), dpi=150)
    lbls = list(stages_ms.keys())
    vals_s = [v / 1000.0 for v in stages_ms.values()]
    cols = ["#4C72B0", "#4C72B0", "#55A868", "#55A868", "#2E7D32", "#1F9E89", "#CCB974", "#8172B3", "#DD8452", "#C44E52", "#7A1F24"]
    y_pos = np.arange(len(lbls))
    bars = ax2.barh(y_pos, vals_s, color=cols, height=0.65)
    ax2.set_xscale("log")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(lbls, fontsize=9, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Time (seconds, log scale)")
    ax2.set_title("Phase 6 Fair Stage-by-Stage Runtime Breakdown (Motorcycle, 720×486, D=80)", fontsize=12.5, fontweight="bold")
    for b, v in zip(bars, vals_s):
        txt = f"{v*1000:.1f} ms" if v < 1.0 else f"{v:.2f} s"
        ax2.text(v * 1.15, b.get_y() + b.get_height() / 2, txt, va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0.005, 800.0)
    ax2.grid(axis="x", which="both", alpha=0.3)
    plt.tight_layout()
    fig2.savefig(vis_dir / "summary_12stage_runtime_fairness.png", bbox_inches="tight", facecolor="white")
    plt.close(fig2)

    print("Merged Phase 3 shards, saved final_audit/final_benchmark_results.csv, and rendered summary audit charts!")


if __name__ == "__main__":
    main()
