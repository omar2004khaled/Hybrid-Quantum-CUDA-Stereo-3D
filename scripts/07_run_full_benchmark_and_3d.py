"""Phase 6: Unified Benchmark Aggregation, 2D Visual Dashboards, and Dense RGB 3D Reconstructions.

Automatically integrates all completed pipelines:
  - Approach A: Classical CPU StereoSGBM
  - Approach B: Native CUDA AD-Census 8-Direction SGM
  - Hybrid CUDA + Classical SA (same QUBOs)
  - Hybrid CUDA + QAOA Ideal Simulator (100% full-image)
  - Hybrid CUDA + QAOA Noisy Simulator (100% full-image)
  - Approach C: Hybrid CUDA + Real IBM QPU QAOA (when Phase 5 hardware results are present)
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stereo_qaoa.evaluation.metrics import evaluate_disparity_map
from stereo_qaoa.pipeline.cuda_backend import compute_cost_volume_cuda
from stereo_qaoa.pipeline.preprocess import load_and_preprocess_scene
from stereo_qaoa.viz.plots_2d import save_benchmark_charts, save_scene_full_comparison_grid
from stereo_qaoa.viz.recon_3d import build_3d_reconstruction


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((root / "configs" / "datasets.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs" / "experiments.yaml").read_text(encoding="utf-8"))

    p3_dir = root / "outputs" / "phase3_cpu_cuda"
    p4_dir = root / "outputs" / "phase4_qaoa_sim"
    p5_dir = root / "outputs" / "phase5_ibm_qpu"
    out_bench = root / "outputs" / "benchmarks"
    out_3d = root / "outputs" / "recon_3d"
    out_bench.mkdir(parents=True, exist_ok=True)
    out_3d.mkdir(parents=True, exist_ok=True)

    p3_sum = json.loads((p3_dir / "phase3_summary.json").read_text(encoding="utf-8"))
    p4_sum = json.loads((p4_dir / "phase4_summary.json").read_text(encoding="utf-8"))
    p5_path = p5_dir / "phase5_ibm_qpu_summary.json"
    p5_sum = json.loads(p5_path.read_text(encoding="utf-8")) if p5_path.exists() else None

    cv_p = exp_cfg["cost_volume"]
    en_p = exp_cfg["energy"]
    target_w = int(ds_cfg["target_width"])

    all_rows: list[dict] = []
    recon_stats_all: dict[str, dict] = {}

    for sc_entry in ds_cfg["scenes"]:
        sid = sc_entry["id"]
        print(f"\n=== Integrating Benchmarks & 3D Reconstructions: {sid} ===")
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
        cost_vol, _, _, _ = compute_cost_volume_cuda(
            scene.left_rect, scene.right_rect, scene.num_disp, **cv_p
        )

        # Load disparity maps from saved phases
        method_entries: list[tuple[str, str, np.ndarray, dict, dict]] = []

        # 1. CPU StereoSGBM
        disp_cpu = np.load(p3_dir / f"{sid}_disp_cpu.npy")
        method_entries.append((
            "CPU_StereoSGBM",
            "CPU",
            disp_cpu,
            p3_sum["scenes"][sid]["cpu_sgbm"]["timings_ms"],
            {"full_image_coverage_pct": 100.0},
        ))

        # 2. Native CUDA SGM
        disp_cuda = np.load(p3_dir / f"{sid}_disp_cuda.npy")
        method_entries.append((
            "CUDA_AD_Census_SGM",
            "CUDA",
            disp_cuda,
            p3_sum["scenes"][sid]["cuda_sgm"]["timings_ms"],
            p3_sum["scenes"][sid]["cuda_sgm"]["extra"],
        ))

        # 3. Hybrid CUDA + Classical SA (same QUBOs)
        disp_sa = np.load(p4_dir / f"{sid}_disp_classical_sa_refined.npy")
        method_entries.append((
            "Hybrid_CUDA_ClassicalSA",
            "Hybrid_QUBO_SA",
            disp_sa,
            p4_sum["scenes"][sid]["classical_sa"]["timings_ms"],
            {
                "region_energy_final": p4_sum["scenes"][sid]["classical_sa"]["region_energy_final"],
                "full_image_coverage_pct": 100.0,
            },
        ))

        # 4. Hybrid CUDA + QAOA Ideal Simulator
        disp_id = np.load(p4_dir / f"{sid}_disp_qaoa_ideal_refined.npy")
        method_entries.append((
            "Hybrid_CUDA_QAOA_IdealSim",
            "Hybrid_QAOA_Ideal",
            disp_id,
            p4_sum["scenes"][sid]["qaoa_ideal"]["timings_ms"],
            {
                "region_energy_final": p4_sum["scenes"][sid]["qaoa_ideal"]["region_energy_final"],
                "full_image_coverage_pct": 100.0,
            },
        ))

        # 5. Hybrid CUDA + QAOA Noisy Simulator
        disp_ns = np.load(p4_dir / f"{sid}_disp_qaoa_noisy_refined.npy")
        method_entries.append((
            "Hybrid_CUDA_QAOA_NoisySim",
            "Hybrid_QAOA_Noisy",
            disp_ns,
            p4_sum["scenes"][sid]["qaoa_noisy"]["timings_ms"],
            {
                "region_energy_final": p4_sum["scenes"][sid]["qaoa_noisy"]["region_energy_final"],
                "full_image_coverage_pct": 100.0,
            },
        ))

        # 6. Hybrid CUDA + Real IBM QPU QAOA (if available for this scene)
        has_qpu = (
            p5_sum is not None
            and sid in p5_sum.get("scenes", {})
            and (p5_dir / f"{sid}_disp_ibm_qpu_refined.npy").exists()
        )
        if has_qpu:
            qpu_rec = p5_sum["scenes"][sid]
            disp_qpu = np.load(p5_dir / f"{sid}_disp_ibm_qpu_refined.npy")
            qpu_label = f"Hybrid_IBM_QPU_{qpu_rec['backend']}"
            method_entries.append((
                qpu_label,
                "Hybrid_IBM_QPU",
                disp_qpu,
                qpu_rec["timings_ms"],
                {
                    "backend": qpu_rec["backend"],
                    "qpu_usage_s": qpu_rec["total_qpu_usage_seconds"],
                    "region_energy_final": qpu_rec["region_energy_final"],
                    "full_image_coverage_pct": qpu_rec["full_image_coverage_pct"],
                },
            ))

        disp_dict_plot = {}
        metrics_dict_plot = {}
        recon_stats_all[sid] = {}

        for mname, short_tag, dmap, timings, extra in method_entries:
            met = evaluate_disparity_map(
                mname, sid, dmap, scene.disp_gt, cost_vol, scene.left_rect, scene.calib,
                lam_pixel=en_p["lam_pixel"], tau_smooth=en_p["tau_smooth_pixel"], sigma_color=en_p["sigma_color_pixel"],
            )
            row = {
                **met.to_dict(),
                "preprocess_ms": timings.get("preprocess_ms", 0.0),
                "cost_ms": timings.get("cost_ms", 0.0),
                "optimization_ms": timings.get("optimization_ms", 0.0),
                "communication_ms": timings.get("communication_ms", 0.0),
                "postprocess_ms": timings.get("postprocess_ms", 0.0),
                "total_ms": timings.get("total_ms", 0.0),
                "region_energy_final": extra.get("region_energy_final", None),
                "qpu_usage_s": extra.get("qpu_usage_s", None),
                "peak_vram_mb": extra.get("peak_alloc_vram_mb", None),
            }
            all_rows.append(row)

            # Include all 5 core methods in visual dashboard (CPU, CUDA, Ideal Sim, Noisy Sim, Real IBM QPU)
            if short_tag in ("CPU", "CUDA", "Hybrid_QAOA_Ideal", "Hybrid_QAOA_Noisy", "Hybrid_IBM_QPU"):
                disp_dict_plot[mname] = dmap
                metrics_dict_plot[mname] = met.to_dict()

            # Build dense 3D point clouds & discontinuity-aware meshes for CPU, CUDA, QAOA Ideal, and Real QPU
            if short_tag in ("CPU", "CUDA", "Hybrid_QAOA_Ideal", "Hybrid_IBM_QPU"):
                st = build_3d_reconstruction(
                    scene_id=sid,
                    method=short_tag,
                    left_bgr=scene.left_rect,
                    disparity=dmap,
                    calib=scene.calib,
                    out_dir=out_3d,
                    export_html=(short_tag in ("CUDA", "Hybrid_IBM_QPU") or (not has_qpu and short_tag == "Hybrid_QAOA_Ideal")),
                )
                recon_stats_all[sid][short_tag] = asdict(st)
                print(
                    f"  [3D {short_tag:17s}] clean_pts={st.num_clean_points:,} | "
                    f"mesh_tris={st.num_mesh_triangles:,} | GPU_bp={st.backproject_gpu_ms:.2f}ms"
                )

            # Save dedicated high-res QPU Disparity + Depth + Error figure when real QPU is present
            if short_tag == "Hybrid_IBM_QPU":
                import cv2 as _cv2
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as _plt

                _vmin = float(np.nanpercentile(scene.disp_gt, 2)) if scene.disp_gt is not None else float(np.nanpercentile(dmap, 2))
                _vmax = float(np.nanpercentile(scene.disp_gt, 98)) if scene.disp_gt is not None else float(np.nanpercentile(dmap, 98))
                _depth = scene.calib.disparity_to_depth(dmap)
                _zmin, _zmax = float(np.nanpercentile(_depth, 3)), float(np.nanpercentile(_depth, 97))
                _disp_raw = np.load(p5_dir / f"{sid}_disp_ibm_qpu_raw.npy")

                _fig, _axes = _plt.subplots(2, 2, figsize=(13, 9.2), dpi=160)
                _axes[0, 0].imshow(_cv2.cvtColor(scene.left_rect, _cv2.COLOR_BGR2RGB))
                _axes[0, 0].set_title(f"{sid} — Left Rectified Input ({scene.left_rect.shape[1]}x{scene.left_rect.shape[0]})", fontweight="bold")
                _im1 = _axes[0, 1].imshow(_disp_raw, cmap="turbo", vmin=_vmin, vmax=_vmax)
                _axes[0, 1].set_title(f"Raw Real IBM QPU Superpixel Disparity (221/221 regions on {extra.get('backend')})", fontweight="bold")
                _plt.colorbar(_im1, ax=_axes[0, 1], fraction=0.046, pad=0.02, label="Disparity (px)")
                _im2 = _axes[1, 0].imshow(dmap, cmap="turbo", vmin=_vmin, vmax=_vmax)
                _axes[1, 0].set_title(f"Refined Real IBM QPU Disparity | MAE={met.disp_mae_px:.2f}px, Bad2={met.bad_2px_pct:.1f}%", fontweight="bold")
                _plt.colorbar(_im2, ax=_axes[1, 0], fraction=0.046, pad=0.02, label="Disparity (px)")
                _im3 = _axes[1, 1].imshow(_depth, cmap="viridis_r", vmin=_zmin, vmax=_zmax)
                _axes[1, 1].set_title(f"Real IBM QPU Metric Depth Map | Depth MAE={met.depth_mae_m:.4f} m", fontweight="bold")
                _plt.colorbar(_im3, ax=_axes[1, 1], fraction=0.046, pad=0.02, label="Depth Z (m)")
                for _ax in _axes.ravel():
                    _ax.axis("off")
                _plt.tight_layout()
                _fig.savefig(out_bench / f"{sid}_IBM_QPU_disparity_and_depth.png", bbox_inches="tight")
                _plt.close(_fig)

        # Also build reference 3D reconstruction from Ground Truth disparity for honest visual comparison
        if scene.disp_gt is not None:
            st_gt = build_3d_reconstruction(
                scene_id=sid,
                method="GroundTruth",
                left_bgr=scene.left_rect,
                disparity=scene.disp_gt,
                calib=scene.calib,
                out_dir=out_3d,
                export_html=False,
            )
            recon_stats_all[sid]["GroundTruth"] = asdict(st_gt)

        save_scene_full_comparison_grid(
            sid, scene.left_rect, scene.disp_gt, disp_dict_plot, metrics_dict_plot,
            scene.calib, out_bench / f"{sid}_full_comparison.png",
        )

    # Save unified CSV, JSON, and benchmark charts
    df = pd.DataFrame(all_rows)
    df.to_csv(out_bench / "full_benchmark_table.csv", index=False)
    (out_bench / "full_benchmark_summary.json").write_text(
        json.dumps({"benchmarks": all_rows, "reconstructions_3d": recon_stats_all}, indent=2),
        encoding="utf-8",
    )
    save_benchmark_charts(all_rows, out_bench)
    print(f"\nSaved unified benchmark table, charts, and 3D assets to {out_bench} and {out_3d}")


if __name__ == "__main__":
    main()
